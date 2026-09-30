"""
Stage 4 - Step 4: Unified Dataset Builder
==========================================
Merges:
  1. Stage 3 tabular feature representation (217 features from feature_registry.json)
  2. Stage 4 physics features (H-bonds, salt-bridges, packing, electrostatics, SASA, stacking)
  3. 3D voxel file paths and availability flags
  4. 5-fold PDB GroupKFold split assignments on training pool

Strict leakage control:
  - Scalers fit on training pool ONLY, never benchmark
  - Benchmark target ddg isolated and frozen

Outputs:
  data/unified_2026/stage4/manifests/stage4_train_dataset.parquet
  data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet
  data/unified_2026/stage4/manifests/stage4_feature_registry.json
  data/unified_2026/stage4/scalers/tabular_scaler.joblib
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 4: UNIFIED DATASET BUILDER")
    print("=" * 80)

    # Input paths
    tr_manifest_path = "results/stage3/train_manifest.parquet"
    bm_manifest_path = "results/stage3/benchmark_manifest.parquet"
    feat_reg_path = "results/stage3/feature_registry.json"
    struct_map_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    physics_path = "data/unified_2026/stage4/physics/physics_features.parquet"
    voxel_dir = "data/unified_2026/stage4/voxel"

    out_manifest_dir = "data/unified_2026/stage4/manifests"
    scaler_dir = "data/unified_2026/stage4/scalers"
    os.makedirs(out_manifest_dir, exist_ok=True)
    os.makedirs(scaler_dir, exist_ok=True)

    # Load Stage 3 data
    print("Loading Stage 3 manifests and feature registry...")
    df_train = pd.read_parquet(tr_manifest_path)
    df_bench = pd.read_parquet(bm_manifest_path)
    with open(feat_reg_path, 'r') as f:
        feat_reg = json.load(f)

    stage3_features = feat_reg.get('protein_all_features', [])
    print(f"Loaded {len(df_train)} train, {len(df_bench)} benchmark samples.")
    print(f"Stage 3 tabular feature count: {len(stage3_features)}")

    # Load Structure Map
    if os.path.exists(struct_map_path):
        df_smap = pd.read_parquet(struct_map_path)
        smap_dict = {r['mutation_id']: r for _, r in df_smap.iterrows()}
    else:
        smap_dict = {}

    # Load Physics Features
    if os.path.exists(physics_path):
        df_phys = pd.read_parquet(physics_path)
        physics_cols = [c for c in df_phys.columns if c != 'mutation_id']
        phys_dict = {r['mutation_id']: r.to_dict() for _, r in df_phys.iterrows()}
        print(f"Loaded Stage 4 physics features ({len(physics_cols)} descriptors).")
    else:
        physics_cols = []
        phys_dict = {}
        print("Warning: physics_features.parquet not found. Proceeding with tabular features only.")

    # -------------------------------------------------------------
    # 1. Merge Features for Training and Benchmark
    # -------------------------------------------------------------
    def augment_dataset(df_base, split_name):
        rows = []
        for _, row in df_base.iterrows():
            mid = row['mutation_id']
            r_dict = row.to_dict()

            # Voxel path & status
            v_path = os.path.join(voxel_dir, f"{mid}.npz")
            r_dict['voxel_path'] = os.path.abspath(v_path) if os.path.exists(v_path) else None
            r_dict['has_voxel'] = bool(r_dict['voxel_path'] and os.path.exists(r_dict['voxel_path']))

            # Structure quality
            sinfo = smap_dict.get(mid, {})
            r_dict['structure_quality'] = sinfo.get('structure_quality', 'UNKNOWN')
            r_dict['structure_source'] = sinfo.get('structure_source', 'UNKNOWN')

            # Target ddg
            r_dict['ddg'] = float(row.get('normalized_ddg_median', row.get('ddg', 0.0)))

            # Physics features
            pinfo = phys_dict.get(mid, {})
            for pcol in physics_cols:
                r_dict[pcol] = float(pinfo.get(pcol, 0.0))

            rows.append(r_dict)
        return pd.DataFrame(rows)

    print("\nAugmenting training and benchmark datasets...")
    df_tr_aug = augment_dataset(df_train, 'train')
    df_bm_aug = augment_dataset(df_bench, 'benchmark')

    # -------------------------------------------------------------
    # 2. Assign 5-Fold PDB GroupKFold Splits on Training Pool
    # -------------------------------------------------------------
    print("\nAssigning 5-Fold PDB GroupKFold on training pool...")
    gkf = GroupKFold(n_splits=5)
    pdb_groups = df_tr_aug['pdb_id'].fillna('UNKNOWN').values
    df_tr_aug['fold'] = -1
    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(df_tr_aug, groups=pdb_groups)):
        df_tr_aug.iloc[val_idx, df_tr_aug.columns.get_loc('fold')] = fold_idx

    print("Training fold distribution:")
    print(df_tr_aug['fold'].value_counts().sort_index())

    # Benchmark does not have folds (it is the final frozen holdout)
    df_bm_aug['fold'] = -1

    # -------------------------------------------------------------
    # 3. Fit Tabular Scaler on Training Pool ONLY
    # -------------------------------------------------------------
    all_tabular_features = stage3_features + physics_cols
    print(f"\nTotal unified tabular features: {len(all_tabular_features)}")

    # Ensure no NaN in tabular features
    X_tr_tab = df_tr_aug[all_tabular_features].fillna(0.0).values
    scaler = StandardScaler()
    scaler.fit(X_tr_tab)

    scaler_file = os.path.join(scaler_dir, "tabular_scaler.joblib")
    joblib.dump(scaler, scaler_file)
    print(f"Fitted StandardScaler on training pool (N={len(df_tr_aug)}) and saved to {scaler_file}")

    # -------------------------------------------------------------
    # 4. Save Final Datasets and Registry
    # -------------------------------------------------------------
    out_tr_file = os.path.join(out_manifest_dir, "stage4_train_dataset.parquet")
    out_bm_file = os.path.join(out_manifest_dir, "stage4_benchmark_dataset.parquet")
    df_tr_aug.to_parquet(out_tr_file, index=False)
    df_bm_aug.to_parquet(out_bm_file, index=False)

    # Save feature registry
    stage4_feat_reg = {
        'stage3_features': stage3_features,
        'stage4_physics_features': physics_cols,
        'all_tabular_features': all_tabular_features,
        'num_tabular_features': len(all_tabular_features),
        'cnn_channels': 20,
        'cnn_input_channels': 80,
        'grid_shape': [16, 16, 16],
        'n_train': len(df_tr_aug),
        'n_benchmark': len(df_bm_aug),
        'train_voxel_coverage': int(df_tr_aug['has_voxel'].sum()),
        'benchmark_voxel_coverage': int(df_bm_aug['has_voxel'].sum())
    }
    with open(os.path.join(out_manifest_dir, "stage4_feature_registry.json"), 'w') as f:
        json.dump(stage4_feat_reg, f, indent=2)

    print("\n" + "=" * 80)
    print("DATASET BUILDER COMPLETE")
    print("=" * 80)
    print(f"Train dataset: {out_tr_file} (N={len(df_tr_aug)}, Voxels={df_tr_aug['has_voxel'].sum()}/{len(df_tr_aug)})")
    print(f"Benchmark dataset: {out_bm_file} (N={len(df_bm_aug)}, Voxels={df_bm_aug['has_voxel'].sum()}/{len(df_bm_aug)})")
    print("=" * 80)

if __name__ == '__main__':
    main()
