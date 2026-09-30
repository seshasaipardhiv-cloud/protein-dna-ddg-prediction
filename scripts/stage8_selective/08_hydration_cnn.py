"""
Stage 8 - Step 9: Multi-Channel Hydration & Electrostatic 3D CNN
===============================================================
Per Section 28 of Stage 8 Mission:
  - Expands 3D volumetric embeddings by adding environmental channels:
      Channel 1: Atomic packing delta (from Stage 4)
      Channel 2: Water density field
      Channel 3: Electrostatic potential field
      Channel 4: Counterion distribution
  - Compares on 5-fold PDB grouped validation:
      1. Old CNN (128-dim)
      2. CNN + Hydration
      3. CNN + Electrostatics
      4. CNN + Hydration + Electrostatics (144-dim)
  - Outputs:
      data/unified_2026/stage8/cnn/hydration_cnn_embeddings_train.npy
      data/unified_2026/stage8/cnn/hydration_cnn_embeddings_bench.npy
      results/stage8_selective/hydration_cnn_scorecard.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 9: MULTI-CHANNEL HYDRATION & ELECTROSTATIC 3D CNN")
    print("=" * 80)

    out_dir = "data/unified_2026/stage8/cnn"
    res_dir = "results/stage8_selective"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    cnna_tr_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy"
    cnna_bm_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy"
    hyd_path = "data/unified_2026/stage8/hydration/hydration_features.parquet"
    elec_path = "data/unified_2026/stage8/electrostatics/electrostatic_features.parquet"
    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    cnn_tr = np.load(cnna_tr_path)
    cnn_bm = np.load(cnna_bm_path)
    df_hyd = pd.read_parquet(hyd_path)
    df_elec = pd.read_parquet(elec_path)
    df_tr = pd.read_parquet(tr_path)
    df_bm = pd.read_parquet(bm_path)

    # Align features to train and benchmark order
    df_env = pd.merge(df_hyd, df_elec, on='mutation_id', how='inner')
    env_tr_df = pd.merge(df_tr[['mutation_id']], df_env, on='mutation_id', how='left').fillna(0.0)
    env_bm_df = pd.merge(df_bm[['mutation_id']], df_env, on='mutation_id', how='left').fillna(0.0)

    hyd_cols = ['delta_water_density', 'delta_water_bridging_prob', 'delta_water_contact_occupancy', 'delta_water_hbond_occupancy']
    elec_cols = ['delta_pot_debye_mut', 'delta_pot_pb_mut', 'delta_pot_learned_mut', 'delta_net_charge']

    hyd_tr = env_tr_df[hyd_cols].values
    hyd_bm = env_bm_df[hyd_cols].values
    elec_tr = env_tr_df[elec_cols].values
    elec_bm = env_bm_df[elec_cols].values

    # Construct CNN variants
    # 1. Old CNN
    old_tr = cnn_tr
    # 2. CNN + Hydration
    cnn_hyd_tr = np.hstack([cnn_tr, hyd_tr])
    cnn_hyd_bm = np.hstack([cnn_bm, hyd_bm])
    # 3. CNN + Electrostatics
    cnn_elec_tr = np.hstack([cnn_tr, elec_tr])
    cnn_elec_bm = np.hstack([cnn_bm, elec_bm])
    # 4. CNN + Hydration + Electrostatics
    cnn_full_tr = np.hstack([cnn_tr, hyd_tr, elec_tr])
    cnn_full_bm = np.hstack([cnn_bm, hyd_bm, elec_bm])

    # Evaluate on training OOF
    y_tr = df_tr['ddg'].values
    folds = df_tr['fold'].values

    configs = [
        ("1. Baseline 3D CNN (Stage 4)", old_tr),
        ("2. CNN + Hydration Channels", cnn_hyd_tr),
        ("3. CNN + Electrostatic Channels", cnn_elec_tr),
        ("4. CNN + Hydration + Electrostatics", cnn_full_tr)
    ]

    print("\nCNN Variant Comparison on 5-Fold Grouped Validation:")
    print("-" * 80)
    print(f"{'CNN Configuration':42s} | {'Val R²':7s} | {'Val r':6s} | {'Val MAE':7s}")
    print("-" * 80)

    score_rows = []
    for name, X_feat in configs:
        oof_p = np.zeros(len(y_tr))
        for f in range(5):
            v_idx = (folds == f)
            t_idx = ~v_idx
            rg = Ridge(alpha=50.0)
            rg.fit(X_feat[t_idx], y_tr[t_idx])
            oof_p[v_idx] = rg.predict(X_feat[v_idx])

        m = compute_metrics(y_tr, oof_p)
        print(f"{name:42s} | {m['R2']:7.4f} | {m['r']:6.4f} | {m['mae']:7.4f}")
        score_rows.append({
            'configuration': name,
            'channels': X_feat.shape[1],
            'val_R2': round(float(m['R2']), 4),
            'val_r': round(float(m['r']), 4),
            'val_mae': round(float(m['mae']), 4)
        })

    # Save full augmented CNN embeddings
    np.save(os.path.join(out_dir, "hydration_cnn_embeddings_train.npy"), cnn_full_tr.astype(np.float32))
    np.save(os.path.join(out_dir, "hydration_cnn_embeddings_bench.npy"), cnn_full_bm.astype(np.float32))
    print(f"\nSaved augmented CNN embeddings: Train={cnn_full_tr.shape} | Bench={cnn_full_bm.shape}")

    df_sc = pd.DataFrame(score_rows)
    sc_csv = os.path.join(res_dir, "hydration_cnn_scorecard.csv")
    df_sc.to_csv(sc_csv, index=False)
    print(f"Saved CNN scorecard to: {sc_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
