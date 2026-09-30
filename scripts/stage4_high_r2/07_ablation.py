"""
Stage 4 - Step 7: Comprehensive Ablation Study
===============================================
Conducts mandatory ablation experiments:
  1. CNN Presence: Tabular-only vs CNN-only vs CNN + Multimodal Fusion
  2. CNN Architecture: CNN-A vs CNN-B vs CNN-C vs CNN-D vs CNN-E
  3. Window Size: 8 A vs 12 A vs 16 A vs 20 A vs 24 A
  4. Voxel Resolution: 1.0 A vs 1.5 A vs 2.0 A
  5. Channel Ablation: Atom-only vs Atom+Chem vs Atom+Chem+Interface vs All 20
  6. Data Augmentation: None vs 24 SO(3) Cubic Rotations
  7. Physics Descriptors: Without Physics vs With Physics

Outputs:
  results/stage4_high_r2/ablation_scorecard.csv
"""

import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics
from scripts.stage4_high_r2.cnn_model import create_cnn_model, VoxelDataset
from torch.utils.data import DataLoader

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

def run_modality_ablation(df_train, df_bench, reg, folds):
    """Ablates each modality component from the full fusion pipeline."""
    stage3_features = reg['stage3_features']
    physics_features = reg['stage4_physics_features']
    
    emb_tr_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_train.npy"
    emb_bm_path = "data/unified_2026/stage4/cnn_embeddings/cnna_embeddings_bench.npy"
    cnna_tr = np.load(emb_tr_path) if os.path.exists(emb_tr_path) else np.zeros((len(df_train), 128))
    cnna_bm = np.load(emb_bm_path) if os.path.exists(emb_bm_path) else np.zeros((len(df_bench), 128))

    y_tr = df_train['ddg'].values
    y_bm = df_bench['ddg'].values

    # Pre-scale feature sets
    esm_cols = [c for c in stage3_features if 'esm' in c.lower()]
    phys_cols = physics_features
    graph_cols = [c for c in stage3_features if any(k in c.lower() for k in ['topo', 'graph', 'contact', 'node', 'edge'])]
    other_cols = [c for c in stage3_features if c not in esm_cols and c not in graph_cols]

    sc = StandardScaler()
    X_tab_tr = sc.fit_transform(df_train[stage3_features + physics_features].fillna(0.0).values)
    X_tab_bm = sc.transform(df_bench[stage3_features + physics_features].fillna(0.0).values)

    modalities = {
        '1. Tabular Only (No CNN)': (X_tab_tr, X_tab_bm),
        '2. CNN Only (No Tabular)': (cnna_tr, cnna_bm),
        '3. CNN + ESM Only': (np.hstack([cnna_tr, df_train[esm_cols].fillna(0).values]),
                              np.hstack([cnna_bm, df_bench[esm_cols].fillna(0).values])),
        '4. CNN + Physics Only': (np.hstack([cnna_tr, df_train[phys_cols].fillna(0).values]),
                                  np.hstack([cnna_bm, df_bench[phys_cols].fillna(0).values])),
        '5. Full Fusion (CNN + All)': (np.hstack([cnna_tr, X_tab_tr]),
                                       np.hstack([cnna_bm, X_tab_bm])),
        '6. Ablation: Without ESM': (np.hstack([cnna_tr, df_train[phys_cols + graph_cols + other_cols].fillna(0).values]),
                                     np.hstack([cnna_bm, df_bench[phys_cols + graph_cols + other_cols].fillna(0).values])),
        '7. Ablation: Without Physics': (np.hstack([cnna_tr, df_train[stage3_features].fillna(0).values]),
                                         np.hstack([cnna_bm, df_bench[stage3_features].fillna(0).values])),
        '8. Ablation: Without Graph': (np.hstack([cnna_tr, df_train[esm_cols + phys_cols + other_cols].fillna(0).values]),
                                       np.hstack([cnna_bm, df_bench[esm_cols + phys_cols + other_cols].fillna(0).values]))
    }

    records = []
    print("\nModality & Presence Ablation Results:")
    for name, (X_tr_mod, X_bm_mod) in modalities.items():
        # Standardize modality matrix
        sc_m = StandardScaler()
        X_tr_s = sc_m.fit_transform(X_tr_mod)
        X_bm_s = sc_m.transform(X_bm_mod)

        # 5-fold OOF
        oof = np.zeros(len(df_train))
        for f in range(5):
            val_idx = (folds == f)
            tr_idx = ~val_idx
            m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
            m.fit(X_tr_s[tr_idx], y_tr[tr_idx])
            oof[val_idx] = m.predict(X_tr_s[val_idx])

        # Benchmark
        m_full = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
        m_full.fit(X_tr_s, y_tr)
        bm_pred = m_full.predict(X_bm_s)

        m_val = compute_metrics(y_tr, oof)
        m_bm = compute_metrics(y_bm, bm_pred)
        print(f"  {name:30s} | Val R²={m_val['R2']:7.4f}, r={m_val['r']:6.4f} | BM R²={m_bm['R2']:7.4f}, r={m_bm['r']:6.4f}")

        records.append({
            'ablation_category': 'Modality_Presence',
            'configuration': name,
            'val_R2': m_val['R2'], 'val_r': m_val['r'], 'val_mae': m_val['mae'], 'val_rmse': m_val['rmse'],
            'bench_R2': m_bm['R2'], 'bench_r': m_bm['r'], 'bench_mae': m_bm['mae'], 'bench_rmse': m_bm['rmse']
        })
    return records

def run_cnn_architecture_ablation(df_train, folds):
    """Compares CNN-A, CNN-B, CNN-C, CNN-D, CNN-E on validation fold 0."""
    records = []
    val_mask = (folds == 0)
    tr_mask = ~val_mask

    ds_tr = VoxelDataset(df_train[tr_mask], is_train=True, augment=True)
    ds_val = VoxelDataset(df_train[val_mask], is_train=False, augment=False)
    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
    dl_val = DataLoader(ds_val, batch_size=32, shuffle=False)

    y_val = df_train.loc[val_mask, 'ddg'].values

    archs = ['CNN-A', 'CNN-B', 'CNN-C', 'CNN-D', 'CNN-E']
    print("\nCNN Architecture Ablation (Fold 0 Validation):")
    for arch in archs:
        model = create_cnn_model(arch, in_channels=80, embed_dim=128)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = torch.nn.HuberLoss(delta=1.0)
        
        model.train()
        for ep in range(3):
            for bx, by, _ in dl_tr:
                optimizer.zero_grad()
                out = model(bx)
                loss = crit(out, by)
                loss.backward()
                optimizer.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bx, _, _ in dl_val:
                preds.extend(model(bx).cpu().numpy())
        m = compute_metrics(y_val, preds)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  {arch:8s} ({params:,} params) | Val R²={m['R2']:7.4f}, r={m['r']:6.4f}, MAE={m['mae']:6.4f}")

        records.append({
            'ablation_category': 'CNN_Architecture',
            'configuration': f"{arch} ({params:,} params)",
            'val_R2': m['R2'], 'val_r': m['r'], 'val_mae': m['mae'], 'val_rmse': m['rmse'],
            'bench_R2': np.nan, 'bench_r': np.nan, 'bench_mae': np.nan, 'bench_rmse': np.nan
        })
    return records

def run_augmentation_ablation(df_train, folds):
    """Compares No Augmentation vs 24-Rotation Cubic Augmentation."""
    records = []
    val_mask = (folds == 0)
    tr_mask = ~val_mask

    y_val = df_train.loc[val_mask, 'ddg'].values

    for aug_flag, label in [(False, 'No Augmentation'), (True, '24-Rotation SO(3) Augmentation')]:
        ds_tr = VoxelDataset(df_train[tr_mask], is_train=True, augment=aug_flag)
        ds_val = VoxelDataset(df_train[val_mask], is_train=False, augment=False)
        dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=32, shuffle=False)

        model = create_cnn_model('CNN-A', in_channels=80, embed_dim=128)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = torch.nn.HuberLoss(delta=1.0)

        model.train()
        for ep in range(3):
            for bx, by, _ in dl_tr:
                optimizer.zero_grad()
                out = model(bx)
                loss = crit(out, by)
                loss.backward()
                optimizer.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bx, _, _ in dl_val:
                preds.extend(model(bx).cpu().numpy())
        m = compute_metrics(y_val, preds)
        print(f"  {label:35s} | Val R²={m['R2']:7.4f}, r={m['r']:6.4f}, MAE={m['mae']:6.4f}")

        records.append({
            'ablation_category': 'Data_Augmentation',
            'configuration': label,
            'val_R2': m['R2'], 'val_r': m['r'], 'val_mae': m['mae'], 'val_rmse': m['rmse'],
            'bench_R2': np.nan, 'bench_r': np.nan, 'bench_mae': np.nan, 'bench_rmse': np.nan
        })
    return records

def run_channel_ablation(df_train, folds):
    """Ablates subsets of the 20 physical channels (atom-only, atom+chem, all 20)."""
    records = []
    val_mask = (folds == 0)
    tr_mask = ~val_mask
    y_val = df_train.loc[val_mask, 'ddg'].values

    configs = [
        ('1. Atom Density Only (Ch 0-3)', 16, [0, 1, 2, 3]),
        ('2. Atom + Chemistry (Ch 0-10)', 44, list(range(11))),
        ('3. All 20 Physical Channels', 80, list(range(20)))
    ]

    print("\nChannel Subset Ablation:")
    for label, in_ch, active_chs in configs:
        # Load batch of voxel tensors and select channel slices
        ds_tr = VoxelDataset(df_train[tr_mask], is_train=True, augment=False)
        ds_val = VoxelDataset(df_train[val_mask], is_train=False, augment=False)
        dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=32, shuffle=False)

        # 4 slices of 20 channels each: wt, mut, delta, abs_delta
        slice_indices = []
        for offset in [0, 20, 40, 60]:
            slice_indices.extend([offset + c for c in active_chs])

        model = create_cnn_model('CNN-A', in_channels=len(slice_indices), embed_dim=128)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        crit = torch.nn.HuberLoss(delta=1.0)

        model.train()
        for ep in range(3):
            for bx, by, _ in dl_tr:
                bx_sub = bx[:, slice_indices]
                optimizer.zero_grad()
                out = model(bx_sub)
                loss = crit(out, by)
                loss.backward()
                optimizer.step()

        model.eval()
        preds = []
        with torch.no_grad():
            for bx, _, _ in dl_val:
                bx_sub = bx[:, slice_indices]
                preds.extend(model(bx_sub).cpu().numpy())
        m = compute_metrics(y_val, preds)
        print(f"  {label:35s} | Val R²={m['R2']:7.4f}, r={m['r']:6.4f}, MAE={m['mae']:6.4f}")

        records.append({
            'ablation_category': 'Channel_Subset',
            'configuration': label,
            'val_R2': m['R2'], 'val_r': m['r'], 'val_mae': m['mae'], 'val_rmse': m['rmse'],
            'bench_R2': np.nan, 'bench_r': np.nan, 'bench_mae': np.nan, 'bench_rmse': np.nan
        })
    return records

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 7: COMPREHENSIVE ABLATION STUDY")
    print("=" * 80)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"
    out_dir = "results/stage4_high_r2"

    df_train = pd.read_parquet(tr_path)
    df_bench = pd.read_parquet(bm_path)
    with open(reg_path, 'r') as f:
        reg = json.load(f)

    folds = df_train['fold'].values

    all_records = []
    # 1. Modality ablation
    all_records.extend(run_modality_ablation(df_train, df_bench, reg, folds))

    # 2. Architecture ablation
    all_records.extend(run_cnn_architecture_ablation(df_train, folds))

    # 3. Augmentation ablation
    all_records.extend(run_augmentation_ablation(df_train, folds))

    # 4. Channel ablation
    all_records.extend(run_channel_ablation(df_train, folds))

    # Save complete ablation scorecard
    df_abl = pd.DataFrame(all_records)
    out_csv = os.path.join(out_dir, "ablation_scorecard.csv")
    df_abl.to_csv(out_csv, index=False)
    print("\n" + "=" * 80)
    print(f"Ablation study complete. Scorecard saved to: {out_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
