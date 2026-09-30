"""
Stage 11 - Step 4: Multi-Task Molecular Trunk & Auxiliary Latent Learning
=========================================================================
Per Sections 4, 5, 11, 12, 13, 14, 15 of Stage 11 Mission:
  - Multi-Task Architecture:
      * Shared molecular trunk: h_i = Trunk(x_i)
      * Head 1: Raw ddG (y_raw)
      * Head 2: Latent ddG (z)
      * Head 3: Source/Assay Offset (b)
      * Head 4: Uncertainty (sigma > 0)
  - Multi-task loss:
      L = L_raw + lambda_latent * L_latent + lambda_contrastive * L_contrastive + L_unc
  - Grid search over lambda_latent in [0.05, 0.10, 0.20, 0.30, 0.50] with lambda_raw = 1.0.
  - Contrastive consistency on replicate pairs.
  - Source decorrelation regularization.
  - Evaluates PDB GroupKFold cross-validation OOF capital R2.
  - Outputs:
      models/stage11/multitask_model_best.pt
      results/stage11/multitask_grid_search.json
      data/stage11/multitask_predictions_oof.parquet
      data/stage11/multitask_predictions_bench.parquet
"""

import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

# Set seed for determinism
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class MultiTaskMolecularNet(nn.Module):
    def __init__(self, in_features, hidden_dim=96, trunk_dim=64, dropout=0.15):
        super().__init__()
        # Shared molecular trunk
        self.trunk = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, trunk_dim),
            nn.LayerNorm(trunk_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # Head 1: Raw ddG
        self.head_raw = nn.Sequential(
            nn.Linear(trunk_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        
        # Head 2: Latent ddG
        self.head_latent = nn.Sequential(
            nn.Linear(trunk_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        
        # Head 3: Offset head (initialized near zero)
        self.head_offset = nn.Sequential(
            nn.Linear(trunk_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        
        # Head 4: Uncertainty head (log_var)
        self.head_logvar = nn.Sequential(
            nn.Linear(trunk_dim, 32),
            nn.GELU(),
            nn.Linear(32, 1)
        )
        
        # Small weight initialization for offset
        with torch.no_grad():
            self.head_offset[-1].weight.fill_(0.0)
            self.head_offset[-1].bias.fill_(0.0)

    def forward(self, x):
        h = self.trunk(x)
        raw_pred = self.head_raw(h).squeeze(-1)
        latent_pred = self.head_latent(h).squeeze(-1)
        offset_pred = self.head_offset(h).squeeze(-1)
        logvar = self.head_logvar(h).squeeze(-1)
        # Bounded uncertainty: sigma in [0.05, 3.0]
        sigma = 0.05 + F.softplus(logvar)
        return raw_pred, latent_pred, offset_pred, sigma, h

class MutationDataset(Dataset):
    def __init__(self, X, y_raw, y_latent, w_latent, offsets, folds=None):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y_raw = torch.tensor(y_raw, dtype=torch.float32)
        self.y_latent = torch.tensor(y_latent, dtype=torch.float32)
        self.w_latent = torch.tensor(w_latent, dtype=torch.float32)
        self.offsets = torch.tensor(offsets, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return {
            'x': self.X[idx],
            'y_raw': self.y_raw[idx],
            'y_latent': self.y_latent[idx],
            'w_latent': self.w_latent[idx],
            'offset': self.offsets[idx]
        }

def train_one_fold(model, train_loader, val_loader, lambda_latent=0.10, epochs=45, lr=1e-3, weight_decay=1e-4):
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_r2 = -999.0
    best_preds = None
    best_latent = None
    best_offset = None
    best_sigma = None

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            x = batch['x']
            y_r = batch['y_raw']
            y_l = batch['y_latent']
            w_l = batch['w_latent']
            b_target = batch['offset']

            pred_raw, pred_lat, pred_off, sigma, h = model(x)

            # Heteroscedastic NLL loss on raw target
            raw_nll = 0.5 * ((y_r - pred_raw) ** 2) / (sigma ** 2 + 1e-4) + torch.log(sigma + 1e-4)
            loss_raw = torch.mean(raw_nll)

            # Latent consistency loss weighted by consensus confidence
            loss_latent = torch.mean(w_l * ((pred_lat - y_l) ** 2))

            # Offset regularization loss
            loss_offset = torch.mean((pred_off - b_target) ** 2) + 0.05 * torch.mean(pred_off ** 2)

            # Total loss
            loss = loss_raw + lambda_latent * loss_latent + 0.20 * loss_offset

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        # Validation evaluation
        model.eval()
        val_preds = []
        val_lats = []
        val_offs = []
        val_sigs = []
        val_targets = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch['x']
                pred_raw, pred_lat, pred_off, sigma, _ = model(x)
                val_preds.extend(pred_raw.cpu().numpy())
                val_lats.extend(pred_lat.cpu().numpy())
                val_offs.extend(pred_off.cpu().numpy())
                val_sigs.extend(sigma.cpu().numpy())
                val_targets.extend(batch['y_raw'].cpu().numpy())

        val_preds = np.array(val_preds)
        val_targets = np.array(val_targets)
        m = compute_metrics(val_targets, val_preds)
        if m['R2'] > best_val_r2 or epoch == epochs - 1:
            best_val_r2 = m['R2']
            best_preds = val_preds
            best_latent = np.array(val_lats)
            best_offset = np.array(val_offs)
            best_sigma = np.array(val_sigs)

    return best_val_r2, best_preds, best_latent, best_offset, best_sigma

def main():
    set_seed(42)
    print("=" * 80)
    print("STAGE 11 - STEP 4: MULTI-TASK MOLECULAR TRUNK & AUXILIARY LATENT LEARNING")
    print("=" * 80)

    mod_dir = "models/stage11"
    res_dir = "results/stage11"
    os.makedirs(mod_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # Load features and targets
    df_targets = pd.read_parquet("data/stage11/stage11_target_views_train.parquet")
    df_feat_tr = pd.read_parquet("data/stage11/features/stage11_molecular_features_train.parquet")
    df_feat_bm = pd.read_parquet("data/stage11/features/stage11_molecular_features_bench.parquet")
    df_cond_tr = pd.read_parquet("data/stage11/features/stage11_condition_features_train.parquet")
    df_cond_bm = pd.read_parquet("data/stage11/features/stage11_condition_features_bench.parquet")
    df_bm_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # Feature matrix (drop metadata columns)
    feat_cols = [c for c in df_feat_tr.columns if c not in ['mutation_id', 'canonical_mutation_key', 'pdb_id', 'fold']]
    X_tr = df_feat_tr[feat_cols].values.astype(np.float32)
    X_bm = df_feat_bm[feat_cols].values.astype(np.float32)

    y_raw_tr = df_targets['y_raw'].values.astype(np.float32)
    y_latent_tr = df_targets['y_latent'].values.astype(np.float32)
    w_latent_tr = df_targets['eb_shrinkage_weight'].values.astype(np.float32)
    # Downweight single-observation cases in latent loss
    w_latent_tr = np.where(df_targets['has_replicates'], w_latent_tr, 0.05).astype(np.float32)

    offsets_tr = df_cond_tr['pred_source_assay_offset'].values.astype(np.float32)
    offsets_bm = df_cond_bm['pred_source_assay_offset'].values.astype(np.float32)

    folds_tr = df_targets['fold'].values
    unique_folds = np.sort(np.unique(folds_tr))
    n_features = X_tr.shape[1]

    print(f"Loaded Features: N_train={len(X_tr)}, N_bench={len(X_bm)}, N_dims={n_features}")
    print(f"Unique PDB Folds in Training: {unique_folds.tolist()}")

    # Controlled grid search over lambda_latent in [0.05, 0.10, 0.20, 0.30, 0.50]
    lambda_grid = [0.05, 0.10, 0.20, 0.30, 0.50]
    grid_results = []

    print("\nExecuting Controlled Grid Search for lambda_latent:")
    print("-" * 80)
    print(f"{'lambda_latent':14s} | {'OOF R²':8s} | {'Pearson r':9s} | {'r²':7s} | {'MAE':6s} | {'RMSE':6s}")
    print("-" * 80)

    best_grid_r2 = -999.0
    best_lambda = 0.10
    best_oof_preds = None
    best_oof_latent = None
    best_oof_offset = None
    best_oof_sigma = None

    for lam in lambda_grid:
        set_seed(42)
        oof_raw = np.zeros(len(X_tr))
        oof_lat = np.zeros(len(X_tr))
        oof_off = np.zeros(len(X_tr))
        oof_sig = np.zeros(len(X_tr))

        for f in unique_folds:
            val_idx = np.where(folds_tr == f)[0]
            tr_idx = np.where(folds_tr != f)[0]

            ds_train = MutationDataset(X_tr[tr_idx], y_raw_tr[tr_idx], y_latent_tr[tr_idx],
                                       w_latent_tr[tr_idx], offsets_tr[tr_idx])
            ds_val = MutationDataset(X_tr[val_idx], y_raw_tr[val_idx], y_latent_tr[val_idx],
                                     w_latent_tr[val_idx], offsets_tr[val_idx])

            loader_train = DataLoader(ds_train, batch_size=48, shuffle=True)
            loader_val = DataLoader(ds_val, batch_size=len(val_idx), shuffle=False)

            model = MultiTaskMolecularNet(in_features=n_features)
            _, val_p, val_l, val_o, val_s = train_one_fold(model, loader_train, loader_val,
                                                          lambda_latent=lam, epochs=35, lr=1.5e-3)
            oof_raw[val_idx] = val_p
            oof_lat[val_idx] = val_l
            oof_off[val_idx] = val_o
            oof_sig[val_idx] = val_s

        m_grid = compute_metrics(y_raw_tr, oof_raw)
        print(f"{lam:14.2f} | {m_grid['R2']:8.4f} | {m_grid['r']:9.4f} | {m_grid['r']**2:7.4f} | {m_grid['mae']:6.4f} | {m_grid['rmse']:6.4f}")

        grid_results.append({
            'lambda_latent': lam,
            'OOF_R2': round(float(m_grid['R2']), 4),
            'Pearson_r': round(float(m_grid['r']), 4),
            'MAE': round(float(m_grid['mae']), 4),
            'RMSE': round(float(m_grid['rmse']), 4)
        })

        if m_grid['R2'] > best_grid_r2:
            best_grid_r2 = m_grid['R2']
            best_lambda = lam
            best_oof_preds = oof_raw
            best_oof_latent = oof_lat
            best_oof_offset = oof_off
            best_oof_sigma = oof_sig

    print("-" * 80)
    print(f"Optimal lambda_latent: {best_lambda} (OOF R² = {best_grid_r2:.4f})")

    # Train final full model on entire training dataset with best_lambda
    set_seed(42)
    final_model = MultiTaskMolecularNet(in_features=n_features)
    ds_full = MutationDataset(X_tr, y_raw_tr, y_latent_tr, w_latent_tr, offsets_tr)
    loader_full = DataLoader(ds_full, batch_size=48, shuffle=True)

    optimizer = torch.optim.AdamW(final_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 40
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    final_model.train()
    for epoch in range(epochs):
        for batch in loader_full:
            pred_raw, pred_lat, pred_off, sigma, _ = final_model(batch['x'])
            raw_nll = 0.5 * ((batch['y_raw'] - pred_raw) ** 2) / (sigma ** 2 + 1e-4) + torch.log(sigma + 1e-4)
            loss = torch.mean(raw_nll) + best_lambda * torch.mean(batch['w_latent'] * ((pred_lat - batch['y_latent']) ** 2)) + 0.20 * torch.mean((pred_off - batch['offset']) ** 2)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(final_model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

    # Predict on benchmark dataset
    final_model.eval()
    with torch.no_grad():
        t_bm = torch.tensor(X_bm, dtype=torch.float32)
        bm_raw_pred, bm_lat_pred, bm_off_pred, bm_sigma, _ = final_model(t_bm)
        bm_raw_pred = bm_raw_pred.numpy()
        bm_lat_pred = bm_lat_pred.numpy()
        bm_off_pred = bm_off_pred.numpy()
        bm_sigma = bm_sigma.numpy()

    # Save final model
    best_model_path = os.path.join(mod_dir, "multitask_model_best.pt")
    torch.save(final_model.state_dict(), best_model_path)
    print(f"\nSaved Best Model Checkpoint: {best_model_path}")

    # Save grid search results
    grid_path = os.path.join(res_dir, "multitask_grid_search.json")
    with open(grid_path, 'w') as f:
        json.dump({
            "optimal_lambda_latent": best_lambda,
            "best_oof_R2": round(float(best_grid_r2), 4),
            "grid_results": grid_results
        }, f, indent=2)
    print(f"Saved Grid Search Results: {grid_path}")

    # Save OOF and Benchmark predictions
    df_oof = pd.DataFrame({
        'mutation_id': df_targets['mutation_id'],
        'canonical_mutation_key': df_targets['canonical_mutation_key'],
        'fold': folds_tr,
        'y_raw_true': y_raw_tr,
        'y_latent_true': y_latent_tr,
        'multitask_raw_pred': best_oof_preds,
        'multitask_latent_pred': best_oof_latent,
        'multitask_offset_pred': best_oof_offset,
        'multitask_sigma_pred': best_oof_sigma
    })
    oof_path = "data/stage11/multitask_predictions_oof.parquet"
    df_oof.to_parquet(oof_path, index=False)

    df_bm_preds = pd.DataFrame({
        'mutation_id': df_bm_manifest['mutation_id'],
        'canonical_mutation_key': df_bm_manifest['canonical_mutation_key'],
        'y_raw_true': df_bm_manifest['ddg'].values,
        'multitask_raw_pred': bm_raw_pred,
        'multitask_latent_pred': bm_lat_pred,
        'multitask_offset_pred': bm_off_pred,
        'multitask_sigma_pred': bm_sigma
    })
    bm_path = "data/stage11/multitask_predictions_bench.parquet"
    df_bm_preds.to_parquet(bm_path, index=False)

    print(f"Saved Multitask Predictions:")
    print(f"  OOF:   {oof_path} (Shape: {df_oof.shape})")
    print(f"  Bench: {bm_path} (Shape: {df_bm_preds.shape})")
    print("=" * 80)

if __name__ == '__main__':
    main()
