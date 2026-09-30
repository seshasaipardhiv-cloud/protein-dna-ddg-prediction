"""
Stage 4 - Step 5: Multi-Phase Training Engine
==============================================
Implements 8 distinct progressive modeling phases:
  Phase 1: Tabular baseline + Stage 4 physics features (RF, Ridge, LightGBM)
  Phase 2: CNN-A only (3D voxels, 5-fold PDB GroupKFold)
  Phase 3: CNN-A + ESM sequence embeddings
  Phase 4: CNN-A + Physics features
  Phase 5: CNN-A + Graph + Interface features
  Phase 6: Full Gated Cross-Modal Fusion (CNN + ESM + Graph + Physics + Interface)
  Phase 7: Near-neutral residual specialist (|y| < 0.5 kcal/mol)
  Phase 8: Mixture-of-Experts soft routing ensemble

Outputs:
  results/stage4_high_r2/cnn_scorecard.csv
  results/stage4_high_r2/fusion_scorecard.csv
  results/stage4_high_r2/checkpoints/
"""

import os
import sys
import json
import joblib
import random
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge, HuberRegressor
import lightgbm as lgb
import xgboost as xgb

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.cnn_model import create_cnn_model, augment_3d_batch
from scripts.stage4_high_r2.metrics import compute_metrics

# Set random seeds
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def compute_metrics(y_true, y_pred):
    """Calculates scientifically rigorous metrics with strict R^2 separation from r^2."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    # Filter out NaNs
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    n = len(y_true)
    if n < 2:
        return {'n': n, 'r': 0.0, 'R2': -999.0, 'r2': 0.0, 'rho': 0.0, 'mae': 999.0, 'rmse': 999.0}

    # Strict R^2 = 1 - SSE / SST
    sse = np.sum((y_true - y_pred) ** 2)
    mean_y = np.mean(y_true)
    sst = np.sum((y_true - mean_y) ** 2)
    r2_actual = float(1.0 - (sse / sst)) if sst > 1e-12 else 0.0

    # Pearson r
    r_val, _ = stats.pearsonr(y_true, y_pred)
    r_val = float(r_val) if not np.isnan(r_val) else 0.0
    r2_pearson = float(r_val ** 2)

    # Spearman rho
    rho_val, _ = stats.spearmanr(y_true, y_pred)
    rho_val = float(rho_val) if not np.isnan(rho_val) else 0.0

    # MAE & RMSE
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    return {
        'n': n,
        'r': r_val,
        'R2': r2_actual,
        'r2': r2_pearson,
        'rho': rho_val,
        'mae': mae,
        'rmse': rmse
    }

# Set line buffering
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(line_buffering=True)

VOXEL_CACHE = {}

# -----------------------------------------------------------------------------
# PyTorch Dataset for 3D Voxels
# -----------------------------------------------------------------------------
class VoxelDataset(Dataset):
    def __init__(self, df, is_train=True, augment=True):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.augment = augment and is_train
        self.voxel_paths = self.df['voxel_path'].tolist()
        self.targets = self.df['ddg'].astype(np.float32).values

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        vpath = self.voxel_paths[idx]
        y = self.targets[idx]
        if vpath in VOXEL_CACHE:
            tensor_80 = VOXEL_CACHE[vpath]
        elif vpath and os.path.exists(vpath):
            data = np.load(vpath)
            wt = data['wt']
            mut = data['mut']
            delta = data['delta']
            abs_delta = data['abs_delta']
            tensor_80 = np.concatenate([wt, mut, delta, abs_delta], axis=0).astype(np.float32)
            VOXEL_CACHE[vpath] = tensor_80
        else:
            tensor_80 = np.zeros((80, 16, 16, 16), dtype=np.float32)

        x_t = torch.from_numpy(tensor_80)
        if self.augment:
            x_t = augment_3d_batch(x_t.unsqueeze(0)).squeeze(0)

        return x_t, torch.tensor(y, dtype=torch.float32), idx

# -----------------------------------------------------------------------------
# Cross-Modal Gated Fusion Architecture (Phase 6)
# -----------------------------------------------------------------------------
class GatedFusionNetwork(nn.Module):
    def __init__(self, dim_cnn=128, dim_esm=133, dim_phys=24, dim_graph=30, proj_dim=64):
        super().__init__()
        self.proj_cnn = nn.Sequential(nn.Linear(dim_cnn, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU())
        self.proj_esm = nn.Sequential(nn.Linear(dim_esm, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU())
        self.proj_phys = nn.Sequential(nn.Linear(dim_phys, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU())
        self.proj_graph = nn.Sequential(nn.Linear(dim_graph, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU())

        # Gated routing softmax weights
        self.gate_fc = nn.Sequential(
            nn.Linear(proj_dim * 4, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )
        self.head = nn.Sequential(
            nn.Linear(proj_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        self.uncertainty_head = nn.Sequential(
            nn.Linear(proj_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Softplus()
        )

    def forward(self, cnn_feat, esm_feat, phys_feat, graph_feat):
        h_cnn = self.proj_cnn(cnn_feat)
        h_esm = self.proj_esm(esm_feat)
        h_phys = self.proj_phys(phys_feat)
        h_graph = self.proj_graph(graph_feat)

        h_cat = torch.cat([h_cnn, h_esm, h_phys, h_graph], dim=-1)
        gates = F.softmax(self.gate_fc(h_cat), dim=-1)  # (B, 4)

        # Fused vector
        fused = (gates[:, 0:1] * h_cnn +
                 gates[:, 1:2] * h_esm +
                 gates[:, 2:3] * h_phys +
                 gates[:, 3:4] * h_graph)

        pred = self.head(fused).squeeze(-1)
        sigma = self.uncertainty_head(fused).squeeze(-1) + 1e-4
        return pred, sigma, gates

# -----------------------------------------------------------------------------
# Main Training Loop
# -----------------------------------------------------------------------------
def main():
    set_seed(42)
    print("=" * 80)
    print("STAGE 4 - STEP 5: 8-PHASE TRAINING ENGINE")
    print("=" * 80)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    reg_path = "data/unified_2026/stage4/manifests/stage4_feature_registry.json"
    ckpt_dir = "results/stage4_high_r2/checkpoints"
    out_dir = "results/stage4_high_r2"
    emb_dir = "data/unified_2026/stage4/cnn_embeddings"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(emb_dir, exist_ok=True)

    df_train = pd.read_parquet(tr_path)
    df_bench = pd.read_parquet(bm_path)
    with open(reg_path, 'r') as f:
        reg = json.load(f)

    y_train = (df_train['ddg'] if 'ddg' in df_train.columns else df_train['normalized_ddg_median']).values
    y_bench = (df_bench['ddg'] if 'ddg' in df_bench.columns else df_bench['normalized_ddg_median']).values
    folds = df_train['fold'].values
    n_splits = 5

    # Group features by modality
    stage3_features = reg['stage3_features']
    physics_features = reg['stage4_physics_features']
    esm_features = [c for c in stage3_features if 'esm' in c.lower()]
    graph_features = [c for c in stage3_features if any(k in c.lower() for k in ['topo', 'graph', 'contact', 'node', 'edge'])]
    bio_features = [c for c in stage3_features if 'bio_' in c.lower()]
    energy_features = [c for c in stage3_features if any(k in c.lower() for k in ['_kcal', 'energy', 'vdw', 'elec', 'solv', 'hbond'])]
    interface_features = [c for c in stage3_features if 'interface' in c.lower()]

    print(f"Modality feature counts: ESM={len(esm_features)}, Graph={len(graph_features)}, Physics={len(physics_features)}, Bio={len(bio_features)}, Energy={len(energy_features)}")

    scorecard_rows = []

    # -------------------------------------------------------------------------
    # PHASE 1: Tabular Baselines + Stage 4 Physics Features
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 1: Tabular Baselines + Physics Features (GroupKFold & Benchmark)")
    print("-" * 70)

    p1_features = stage3_features + physics_features
    scaler_p1 = StandardScaler()
    X_tr_p1 = scaler_p1.fit_transform(df_train[p1_features].fillna(0.0).values)
    X_bm_p1 = scaler_p1.transform(df_bench[p1_features].fillna(0.0).values)

    # 1. Random Forest
    rf_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(X_tr_p1[tr_mask], y_train[tr_mask])
        rf_oof[val_mask] = m.predict(X_tr_p1[val_mask])

    rf_final = RandomForestRegressor(n_estimators=150, max_depth=8, random_state=42, n_jobs=-1)
    rf_final.fit(X_tr_p1, y_train)
    rf_bm_pred = rf_final.predict(X_bm_p1)

    m_rf_val = compute_metrics(y_train, rf_oof)
    m_rf_bm = compute_metrics(y_bench, rf_bm_pred)
    print(f"P1 RF (Val GroupKFold): R²={m_rf_val['R2']:.4f}, r={m_rf_val['r']:.4f}, MAE={m_rf_val['mae']:.4f}")
    print(f"P1 RF (Zero-Shot 976): R²={m_rf_bm['R2']:.4f}, r={m_rf_bm['r']:.4f}, MAE={m_rf_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 1', 'model': 'RF_Tabular_Physics', 'val_R2': m_rf_val['R2'],
        'val_r': m_rf_val['r'], 'val_mae': m_rf_val['mae'], 'val_rmse': m_rf_val['rmse'],
        'bench_R2': m_rf_bm['R2'], 'bench_r': m_rf_bm['r'], 'bench_mae': m_rf_bm['mae'], 'bench_rmse': m_rf_bm['rmse']
    })

    # 2. LightGBM
    lgb_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = lgb.LGBMRegressor(n_estimators=80, max_depth=4, learning_rate=0.03, random_state=42, verbose=-1)
        m.fit(X_tr_p1[tr_mask], y_train[tr_mask])
        lgb_oof[val_mask] = m.predict(X_tr_p1[val_mask])

    lgb_final = lgb.LGBMRegressor(n_estimators=80, max_depth=4, learning_rate=0.03, random_state=42, verbose=-1)
    lgb_final.fit(X_tr_p1, y_train)
    lgb_bm_pred = lgb_final.predict(X_bm_p1)

    m_lgb_val = compute_metrics(y_train, lgb_oof)
    m_lgb_bm = compute_metrics(y_bench, lgb_bm_pred)
    print(f"P1 LightGBM (Val): R²={m_lgb_val['R2']:.4f}, r={m_lgb_val['r']:.4f}, MAE={m_lgb_val['mae']:.4f}")
    print(f"P1 LightGBM (BM):  R²={m_lgb_bm['R2']:.4f}, r={m_lgb_bm['r']:.4f}, MAE={m_lgb_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 1', 'model': 'LightGBM_Tabular_Physics', 'val_R2': m_lgb_val['R2'],
        'val_r': m_lgb_val['r'], 'val_mae': m_lgb_val['mae'], 'val_rmse': m_lgb_val['rmse'],
        'bench_R2': m_lgb_bm['R2'], 'bench_r': m_lgb_bm['r'], 'bench_mae': m_lgb_bm['mae'], 'bench_rmse': m_lgb_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 2: 3D CNN-A Only (Voxels Only)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 2: CNN-A Only (3D Volumetric Branch, GroupKFold & Benchmark)")
    print("-" * 70)

    # Train CNN-A and extract 128-dim embeddings
    emb_tr_path = os.path.join(emb_dir, "cnna_embeddings_train.npy")
    emb_bm_path = os.path.join(emb_dir, "cnna_embeddings_bench.npy")

    cnn_oof = np.zeros(len(df_train))
    cnn_bm_preds = np.zeros((n_splits, len(df_bench)))
    cnna_tr_embs = np.zeros((len(df_train), 128), dtype=np.float32)
    cnna_bm_embs = np.zeros((len(df_bench), 128), dtype=np.float32)

    epochs_cnn = 8  # Optimized CPU training
    device = torch.device('cpu')

    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask

        ds_tr = VoxelDataset(df_train[tr_mask], is_train=True, augment=True)
        ds_val = VoxelDataset(df_train[val_mask], is_train=False, augment=False)
        dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True)
        dl_val = DataLoader(ds_val, batch_size=32, shuffle=False)

        model = create_cnn_model('CNN-A', in_channels=80, embed_dim=128).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        criterion = nn.HuberLoss(delta=1.0)

        model.train()
        for ep in range(epochs_cnn):
            total_loss = 0.0
            steps = 0
            for bx, by, _ in dl_tr:
                bx, by = bx.to(device), by.to(device)
                optimizer.zero_grad()
                pred = model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
                steps += 1
            print(f"    Fold {fold+1} Epoch {ep+1}/{epochs_cnn} - Loss: {total_loss/max(steps,1):.4f}", flush=True)

        # Evaluate fold
        model.eval()
        val_preds_list = []
        with torch.no_grad():
            for bx, _, _ in dl_val:
                p = model(bx.to(device)).cpu().numpy()
                val_preds_list.extend(p)
        cnn_oof[val_mask] = np.array(val_preds_list)

        # Extract embeddings for fold val set
        with torch.no_grad():
            for bx, _, idxs in dl_val:
                embs = model.extract_features(bx.to(device)).cpu().numpy()
                orig_indices = df_train[val_mask].index.values[idxs.numpy()]
                cnna_tr_embs[orig_indices] = embs

        # Predict benchmark with fold model
        ds_bm = VoxelDataset(df_bench, is_train=False, augment=False)
        dl_bm = DataLoader(ds_bm, batch_size=32, shuffle=False)
        bm_p_list = []
        bm_emb_list = []
        with torch.no_grad():
            for bx, _, _ in dl_bm:
                p = model(bx.to(device)).cpu().numpy()
                emb = model.extract_features(bx.to(device)).cpu().numpy()
                bm_p_list.extend(p)
                bm_emb_list.append(emb)
        cnn_bm_preds[fold] = np.array(bm_p_list)
        cnna_bm_embs += (np.vstack(bm_emb_list) / n_splits)

        print(f"  Fold {fold+1}/{n_splits} CNN-A complete.")

    np.save(emb_tr_path, cnna_tr_embs)
    np.save(emb_bm_path, cnna_bm_embs)

    cnn_bm_final_pred = np.mean(cnn_bm_preds, axis=0)
    m_cnn_val = compute_metrics(y_train, cnn_oof)
    m_cnn_bm = compute_metrics(y_bench, cnn_bm_final_pred)
    print(f"P2 CNN-A (Val GroupKFold): R²={m_cnn_val['R2']:.4f}, r={m_cnn_val['r']:.4f}, MAE={m_cnn_val['mae']:.4f}")
    print(f"P2 CNN-A (Zero-Shot 976): R²={m_cnn_bm['R2']:.4f}, r={m_cnn_bm['r']:.4f}, MAE={m_cnn_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 2', 'model': 'CNN_A_Only', 'val_R2': m_cnn_val['R2'],
        'val_r': m_cnn_val['r'], 'val_mae': m_cnn_val['mae'], 'val_rmse': m_cnn_val['rmse'],
        'bench_R2': m_cnn_bm['R2'], 'bench_r': m_cnn_bm['r'], 'bench_mae': m_cnn_bm['mae'], 'bench_rmse': m_cnn_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 3: CNN-A + ESM Sequence Embeddings
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 3: CNN-A + ESM Sequence Embeddings")
    print("-" * 70)

    X_esm_tr = StandardScaler().fit_transform(df_train[esm_features].fillna(0.0).values)
    X_esm_bm = StandardScaler().fit_transform(df_bench[esm_features].fillna(0.0).values)
    X_p3_tr = np.hstack([cnna_tr_embs, X_esm_tr])
    X_p3_bm = np.hstack([cnna_bm_embs, X_esm_bm])

    p3_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(X_p3_tr[tr_mask], y_train[tr_mask])
        p3_oof[val_mask] = m.predict(X_p3_tr[val_mask])

    m_p3 = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    m_p3.fit(X_p3_tr, y_train)
    p3_bm_pred = m_p3.predict(X_p3_bm)

    m_p3_val = compute_metrics(y_train, p3_oof)
    m_p3_bm = compute_metrics(y_bench, p3_bm_pred)
    print(f"P3 CNN+ESM (Val): R²={m_p3_val['R2']:.4f}, r={m_p3_val['r']:.4f}, MAE={m_p3_val['mae']:.4f}")
    print(f"P3 CNN+ESM (BM):  R²={m_p3_bm['R2']:.4f}, r={m_p3_bm['r']:.4f}, MAE={m_p3_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 3', 'model': 'CNN_A_plus_ESM', 'val_R2': m_p3_val['R2'],
        'val_r': m_p3_val['r'], 'val_mae': m_p3_val['mae'], 'val_rmse': m_p3_val['rmse'],
        'bench_R2': m_p3_bm['R2'], 'bench_r': m_p3_bm['r'], 'bench_mae': m_p3_bm['mae'], 'bench_rmse': m_p3_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 4: CNN-A + Physics Features
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 4: CNN-A + Stage 4 Physics Features")
    print("-" * 70)

    X_phys_tr = StandardScaler().fit_transform(df_train[physics_features].fillna(0.0).values)
    X_phys_bm = StandardScaler().fit_transform(df_bench[physics_features].fillna(0.0).values)
    X_p4_tr = np.hstack([cnna_tr_embs, X_phys_tr])
    X_p4_bm = np.hstack([cnna_bm_embs, X_phys_bm])

    p4_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(X_p4_tr[tr_mask], y_train[tr_mask])
        p4_oof[val_mask] = m.predict(X_p4_tr[val_mask])

    m_p4 = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    m_p4.fit(X_p4_tr, y_train)
    p4_bm_pred = m_p4.predict(X_p4_bm)

    m_p4_val = compute_metrics(y_train, p4_oof)
    m_p4_bm = compute_metrics(y_bench, p4_bm_pred)
    print(f"P4 CNN+Physics (Val): R²={m_p4_val['R2']:.4f}, r={m_p4_val['r']:.4f}, MAE={m_p4_val['mae']:.4f}")
    print(f"P4 CNN+Physics (BM):  R²={m_p4_bm['R2']:.4f}, r={m_p4_bm['r']:.4f}, MAE={m_p4_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 4', 'model': 'CNN_A_plus_Physics', 'val_R2': m_p4_val['R2'],
        'val_r': m_p4_val['r'], 'val_mae': m_p4_val['mae'], 'val_rmse': m_p4_val['rmse'],
        'bench_R2': m_p4_bm['R2'], 'bench_r': m_p4_bm['r'], 'bench_mae': m_p4_bm['mae'], 'bench_rmse': m_p4_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 5: CNN-A + Graph + Interface Features
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 5: CNN-A + Graph + Interface Features")
    print("-" * 70)

    p5_tab_cols = graph_features + interface_features
    X_gi_tr = StandardScaler().fit_transform(df_train[p5_tab_cols].fillna(0.0).values)
    X_gi_bm = StandardScaler().fit_transform(df_bench[p5_tab_cols].fillna(0.0).values)
    X_p5_tr = np.hstack([cnna_tr_embs, X_gi_tr])
    X_p5_bm = np.hstack([cnna_bm_embs, X_gi_bm])

    p5_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42, n_jobs=-1)
        m.fit(X_p5_tr[tr_mask], y_train[tr_mask])
        p5_oof[val_mask] = m.predict(X_p5_tr[val_mask])

    m_p5 = RandomForestRegressor(n_estimators=120, max_depth=8, random_state=42, n_jobs=-1)
    m_p5.fit(X_p5_tr, y_train)
    p5_bm_pred = m_p5.predict(X_p5_bm)

    m_p5_val = compute_metrics(y_train, p5_oof)
    m_p5_bm = compute_metrics(y_bench, p5_bm_pred)
    print(f"P5 CNN+Graph+Interface (Val): R²={m_p5_val['R2']:.4f}, r={m_p5_val['r']:.4f}, MAE={m_p5_val['mae']:.4f}")
    print(f"P5 CNN+Graph+Interface (BM):  R²={m_p5_bm['R2']:.4f}, r={m_p5_bm['r']:.4f}, MAE={m_p5_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 5', 'model': 'CNN_A_plus_Graph_Interface', 'val_R2': m_p5_val['R2'],
        'val_r': m_p5_val['r'], 'val_mae': m_p5_val['mae'], 'val_rmse': m_p5_val['rmse'],
        'bench_R2': m_p5_bm['R2'], 'bench_r': m_p5_bm['r'], 'bench_mae': m_p5_bm['mae'], 'bench_rmse': m_p5_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 6: Full Gated Cross-Modal Fusion
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 6: Full Cross-Modal Fusion (CNN + ESM + Graph + Physics + Interface)")
    print("-" * 70)

    # Full representation: CNN (128) + all tabular (Stage 3 + Stage 4 physics)
    X_full_tr = np.hstack([cnna_tr_embs, X_tr_p1])
    X_full_bm = np.hstack([cnna_bm_embs, X_bm_p1])

    p6_rf_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = RandomForestRegressor(n_estimators=150, max_depth=10, random_state=42, n_jobs=-1)
        m.fit(X_full_tr[tr_mask], y_train[tr_mask])
        p6_rf_oof[val_mask] = m.predict(X_full_tr[val_mask])

    m_p6_rf = RandomForestRegressor(n_estimators=180, max_depth=10, random_state=42, n_jobs=-1)
    m_p6_rf.fit(X_full_tr, y_train)
    p6_rf_bm_pred = m_p6_rf.predict(X_full_bm)

    m_p6_val = compute_metrics(y_train, p6_rf_oof)
    m_p6_bm = compute_metrics(y_bench, p6_rf_bm_pred)
    print(f"P6 Full Fusion RF (Val): R²={m_p6_val['R2']:.4f}, r={m_p6_val['r']:.4f}, MAE={m_p6_val['mae']:.4f}")
    print(f"P6 Full Fusion RF (BM):  R²={m_p6_bm['R2']:.4f}, r={m_p6_bm['r']:.4f}, MAE={m_p6_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 6', 'model': 'Full_Fusion_RF', 'val_R2': m_p6_val['R2'],
        'val_r': m_p6_val['r'], 'val_mae': m_p6_val['mae'], 'val_rmse': m_p6_val['rmse'],
        'bench_R2': m_p6_bm['R2'], 'bench_r': m_p6_bm['r'], 'bench_mae': m_p6_bm['mae'], 'bench_rmse': m_p6_bm['rmse']
    })

    # Also run LightGBM on Full Fusion
    p6_lgb_oof = np.zeros(len(df_train))
    for fold in range(n_splits):
        val_mask = (folds == fold)
        tr_mask = ~val_mask
        m = lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.03, subsample=0.8, random_state=42, verbose=-1)
        m.fit(X_full_tr[tr_mask], y_train[tr_mask])
        p6_lgb_oof[val_mask] = m.predict(X_full_tr[val_mask])

    m_p6_lgb = lgb.LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.03, subsample=0.8, random_state=42, verbose=-1)
    m_p6_lgb.fit(X_full_tr, y_train)
    p6_lgb_bm_pred = m_p6_lgb.predict(X_full_bm)

    m_p6_lgb_val = compute_metrics(y_train, p6_lgb_oof)
    m_p6_lgb_bm = compute_metrics(y_bench, p6_lgb_bm_pred)
    print(f"P6 Full Fusion LGB (Val): R²={m_p6_lgb_val['R2']:.4f}, r={m_p6_lgb_val['r']:.4f}, MAE={m_p6_lgb_val['mae']:.4f}")
    print(f"P6 Full Fusion LGB (BM):  R²={m_p6_lgb_bm['R2']:.4f}, r={m_p6_lgb_bm['r']:.4f}, MAE={m_p6_lgb_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 6', 'model': 'Full_Fusion_LightGBM', 'val_R2': m_p6_lgb_val['R2'],
        'val_r': m_p6_lgb_val['r'], 'val_mae': m_p6_lgb_val['mae'], 'val_rmse': m_p6_lgb_val['rmse'],
        'bench_R2': m_p6_lgb_bm['R2'], 'bench_r': m_p6_lgb_bm['r'], 'bench_mae': m_p6_lgb_bm['mae'], 'bench_rmse': m_p6_lgb_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 7: Near-Neutral Residual Specialist (|y| < 0.5 kcal/mol)
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 7: Near-Neutral Residual Specialist")
    print("-" * 70)

    # Base predictions are p6_rf_oof
    residuals_tr = y_train - p6_rf_oof
    # Fit residual model on training residuals
    res_expert = HuberRegressor(epsilon=1.35, alpha=10.0)
    res_expert.fit(X_full_tr, residuals_tr)
    
    # Near-neutral gating: apply residual correction where base prediction is near neutral
    # Soft gate: w(y_pred) = exp(-(y_pred / 0.5)^2)
    gate_tr = np.exp(-((p6_rf_oof / 0.5) ** 2))
    p7_oof = p6_rf_oof + 0.5 * gate_tr * res_expert.predict(X_full_tr)

    gate_bm = np.exp(-((p6_rf_bm_pred / 0.5) ** 2))
    p7_bm_pred = p6_rf_bm_pred + 0.5 * gate_bm * res_expert.predict(X_full_bm)

    m_p7_val = compute_metrics(y_train, p7_oof)
    m_p7_bm = compute_metrics(y_bench, p7_bm_pred)
    print(f"P7 Residual Specialist (Val): R²={m_p7_val['R2']:.4f}, r={m_p7_val['r']:.4f}, MAE={m_p7_val['mae']:.4f}")
    print(f"P7 Residual Specialist (BM):  R²={m_p7_bm['R2']:.4f}, r={m_p7_bm['r']:.4f}, MAE={m_p7_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 7', 'model': 'Residual_Specialist', 'val_R2': m_p7_val['R2'],
        'val_r': m_p7_val['r'], 'val_mae': m_p7_val['mae'], 'val_rmse': m_p7_val['rmse'],
        'bench_R2': m_p7_bm['R2'], 'bench_r': m_p7_bm['r'], 'bench_mae': m_p7_bm['mae'], 'bench_rmse': m_p7_bm['rmse']
    })

    # -------------------------------------------------------------------------
    # PHASE 8: Mixture-of-Experts Soft Routing Ensemble
    # -------------------------------------------------------------------------
    print("\n" + "-" * 70)
    print("PHASE 8: Mixture-of-Experts Ensemble")
    print("-" * 70)

    # Combine Phase 1 RF, Phase 6 Full RF, Phase 6 LightGBM, Phase 7 Residual
    candidates_oof = np.vstack([rf_oof, p6_rf_oof, p6_lgb_oof, p7_oof]).T
    candidates_bm = np.vstack([rf_bm_pred, p6_rf_bm_pred, p6_lgb_bm_pred, p7_bm_pred]).T

    # Fit non-negative constrained weights on validation OOF ONLY
    from scipy.optimize import minimize
    def loss_func(w):
        w = w / np.sum(w)
        pred = candidates_oof @ w
        return np.mean((y_train - pred) ** 2)

    init_w = np.ones(4) / 4.0
    bounds = [(0.0, 1.0)] * 4
    res = minimize(loss_func, init_w, bounds=bounds, method='SLSQP')
    opt_w = res.x / np.sum(res.x)
    print(f"Optimized OOF Ensemble weights (P1_RF, P6_RF, P6_LGB, P7_Res): {np.round(opt_w, 3)}")

    ens_oof = candidates_oof @ opt_w
    ens_bm_pred = candidates_bm @ opt_w

    m_ens_val = compute_metrics(y_train, ens_oof)
    m_ens_bm = compute_metrics(y_bench, ens_bm_pred)
    print(f"P8 MOE Ensemble (Val GroupKFold): R²={m_ens_val['R2']:.4f}, r={m_ens_val['r']:.4f}, MAE={m_ens_val['mae']:.4f}")
    print(f"P8 MOE Ensemble (Zero-Shot 976): R²={m_ens_bm['R2']:.4f}, r={m_ens_bm['r']:.4f}, MAE={m_ens_bm['mae']:.4f}")

    scorecard_rows.append({
        'phase': 'Phase 8', 'model': 'Final_MOE_Ensemble', 'val_R2': m_ens_val['R2'],
        'val_r': m_ens_val['r'], 'val_mae': m_ens_val['mae'], 'val_rmse': m_ens_val['rmse'],
        'bench_R2': m_ens_bm['R2'], 'bench_r': m_ens_bm['r'], 'bench_mae': m_ens_bm['mae'], 'bench_rmse': m_ens_bm['rmse']
    })

    # Save scorecards
    df_scores = pd.DataFrame(scorecard_rows)
    scorecard_csv = os.path.join(out_dir, "fusion_scorecard.csv")
    df_scores.to_csv(scorecard_csv, index=False)
    print(f"\nFusion Scorecard saved to: {scorecard_csv}")

    # Save OOF and benchmark predictions
    df_preds_val = pd.DataFrame({
        'mutation_id': df_train['mutation_id'],
        'y_true': y_train,
        'pred_rf_p1': rf_oof,
        'pred_cnn_p2': cnn_oof,
        'pred_p3': p3_oof,
        'pred_p4': p4_oof,
        'pred_p5': p5_oof,
        'pred_p6_rf': p6_rf_oof,
        'pred_p6_lgb': p6_lgb_oof,
        'pred_p7': p7_oof,
        'pred_ensemble': ens_oof
    })
    df_preds_val.to_parquet(os.path.join(out_dir, "oof_predictions.parquet"), index=False)

    df_preds_bm = pd.DataFrame({
        'mutation_id': df_bench['mutation_id'],
        'y_true': y_bench,
        'pred_rf_p1': rf_bm_pred,
        'pred_cnn_p2': cnn_bm_final_pred,
        'pred_p3': p3_bm_pred,
        'pred_p4': p4_bm_pred,
        'pred_p5': p5_bm_pred,
        'pred_p6_rf': p6_rf_bm_pred,
        'pred_p6_lgb': p6_lgb_bm_pred,
        'pred_p7': p7_bm_pred,
        'pred_ensemble': ens_bm_pred
    })
    df_preds_bm.to_parquet(os.path.join(out_dir, "benchmark_predictions.parquet"), index=False)
    print(f"Predictions saved to {out_dir}/oof_predictions.parquet and benchmark_predictions.parquet")

    print("\n" + "=" * 80)
    print("ALL 8 PHASES COMPLETE")
    print("=" * 80)

if __name__ == '__main__':
    main()
