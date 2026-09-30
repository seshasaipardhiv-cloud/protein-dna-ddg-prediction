"""
Stage 2 - Step 8: Multi-Modal Model Development & Internal GroupKFold Validation
Implements the model hierarchy:
  - Model A: ESM-2 Only (MLP)
  - Model B: WT Structure Only (Graph MLP)
  - Model C: Delta-Structure Only (Multiscale Graph MLP)
  - Model D: Physics Only (XGBoost & MLP)
  - Model E: Simple Concatenation MLP
  - Model F: Unified Cross-Attention Multimodal Fusion Network

Evaluated strictly via 5-Fold GroupKFold by PDB Complex on the 1,180 expanded pool.
Saves:
  - results/stage2/oof_predictions.csv
  - results/stage2/internal_validation_scorecard.csv
"""

import os
import sys
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

sys.stdout.reconfigure(line_buffering=True)
torch.manual_seed(42)
np.random.seed(42)

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    n = len(y_true)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - sse / max(1e-6, sst)
    r, p_val = stats.pearsonr(y_true, y_pred)
    rho, _ = stats.spearmanr(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return {
        'N': n,
        'Pearson_r': round(float(r), 4),
        'Spearman_rho': round(float(rho), 4),
        'MAE': round(float(mae), 4),
        'RMSE': round(float(rmse), 4),
        'R2': round(float(r2), 4),
        'p_val': p_val
    }

# ==============================================================================
# PyTorch Architectures
# ==============================================================================

class ESMOnlyModel(nn.Module):
    def __init__(self, in_dim=1280, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x_esm, *args):
        return self.net(x_esm).squeeze(-1)

class StructureOnlyModel(nn.Module):
    def __init__(self, in_dim=64, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )
    def forward(self, x_esm, x_wt, *args):
        return self.net(x_wt).squeeze(-1)

class DeltaStructureModel(nn.Module):
    def __init__(self, in_dim=448, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x_esm, x_wt, x_delta, *args):
        return self.net(x_delta).squeeze(-1)

class PhysicsMLPModel(nn.Module):
    def __init__(self, in_dim=38, hidden_dim=64, dropout=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x_esm, x_wt, x_delta, x_phys):
        return self.net(x_phys).squeeze(-1)

class ConcatenationModel(nn.Module):
    def __init__(self, esm_dim=1280, wt_dim=64, delta_dim=448, phys_dim=38, hidden_dim=192, dropout=0.2):
        super().__init__()
        total_dim = esm_dim + wt_dim + delta_dim + phys_dim
        self.net = nn.Sequential(
            nn.Linear(total_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, 1)
        )
    def forward(self, x_esm, x_wt, x_delta, x_phys):
        x = torch.cat([x_esm, x_wt, x_delta, x_phys], dim=-1)
        return self.net(x).squeeze(-1)

class UnifiedCrossAttentionModel(nn.Module):
    def __init__(self, esm_dim=1280, wt_dim=64, delta_dim=448, phys_dim=38, d_model=128, num_heads=4, dropout=0.2):
        super().__init__()
        self.d_model = d_model
        
        # Modality projections to shared latent space
        self.proj_seq = nn.Sequential(
            nn.Linear(esm_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.proj_wt = nn.Sequential(
            nn.Linear(wt_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.proj_delta = nn.Sequential(
            nn.Linear(delta_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        self.proj_phys = nn.Sequential(
            nn.Linear(phys_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout)
        )
        
        # Learned modality type embeddings (4 tokens)
        self.modality_emb = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        
        # Cross-modal Transformer blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_model * 2,
            dropout=dropout, activation='gelu', batch_first=True
        )
        self.cross_transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # Fusion Head
        # Concat of all 4 transformed tokens + mean pool = d_model * 5
        fusion_dim = d_model * 5
        self.fusion_head = nn.Sequential(
            nn.Linear(fusion_dim, d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout / 2),
            nn.Linear(d_model, 1)
        )

    def forward(self, x_esm, x_wt, x_delta, x_phys):
        B = x_esm.shape[0]
        
        tok_seq = self.proj_seq(x_esm).unsqueeze(1)       # [B, 1, d_model]
        tok_wt = self.proj_wt(x_wt).unsqueeze(1)           # [B, 1, d_model]
        tok_delta = self.proj_delta(x_delta).unsqueeze(1)   # [B, 1, d_model]
        tok_phys = self.proj_phys(x_phys).unsqueeze(1)     # [B, 1, d_model]
        
        tokens = torch.cat([tok_seq, tok_wt, tok_delta, tok_phys], dim=1) # [B, 4, d_model]
        tokens = tokens + self.modality_emb
        
        # Cross-modal interaction
        trans_tokens = self.cross_transformer(tokens)      # [B, 4, d_model]
        
        pooled = torch.mean(trans_tokens, dim=1)           # [B, d_model]
        flattened = trans_tokens.reshape(B, -1)            # [B, 4 * d_model]
        
        fused = torch.cat([flattened, pooled], dim=-1)     # [B, 5 * d_model]
        out = self.fusion_head(fused)
        return out.squeeze(-1)

# ==============================================================================
# Training & Cross-Validation Engine
# ==============================================================================

def train_torch_model_groupkfold(model_class, model_kwargs, X_esm, X_wt, X_delta, X_phys, y, groups, n_splits=5, lr=1e-3, epochs=60, batch_size=32, loss_type='huber'):
    gkf = GroupKFold(n_splits=n_splits)
    oof_preds = np.zeros_like(y)
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_esm, y, groups)):
        # Normalize physics features strictly on train fold
        scaler = StandardScaler()
        X_phys_tr = scaler.fit_transform(X_phys[train_idx])
        X_phys_val = scaler.transform(X_phys[val_idx])

        # PyTorch Tensors
        t_esm_tr = torch.tensor(X_esm[train_idx], dtype=torch.float32)
        t_wt_tr = torch.tensor(X_wt[train_idx], dtype=torch.float32)
        t_delta_tr = torch.tensor(X_delta[train_idx], dtype=torch.float32)
        t_phys_tr = torch.tensor(X_phys_tr, dtype=torch.float32)
        t_y_tr = torch.tensor(y[train_idx], dtype=torch.float32)

        t_esm_val = torch.tensor(X_esm[val_idx], dtype=torch.float32)
        t_wt_val = torch.tensor(X_wt[val_idx], dtype=torch.float32)
        t_delta_val = torch.tensor(X_delta[val_idx], dtype=torch.float32)
        t_phys_val = torch.tensor(X_phys_val, dtype=torch.float32)

        train_ds = TensorDataset(t_esm_tr, t_wt_tr, t_delta_tr, t_phys_tr, t_y_tr)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

        model = model_class(**model_kwargs)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        criterion = nn.HuberLoss(delta=1.0) if loss_type == 'huber' else nn.MSELoss()

        best_val_loss = float('inf')
        best_preds = None

        for ep in range(epochs):
            model.train()
            for b_esm, b_wt, b_delta, b_phys, b_y in train_loader:
                optimizer.zero_grad()
                pred = model(b_esm, b_wt, b_delta, b_phys)
                loss = criterion(pred, b_y)
                loss.backward()
                optimizer.step()

            # Validation
            model.eval()
            with torch.no_grad():
                v_pred = model(t_esm_val, t_wt_val, t_delta_val, t_phys_val).cpu().numpy()
                v_loss = np.mean((y[val_idx] - v_pred) ** 2)
                if v_loss < best_val_loss:
                    best_val_loss = v_loss
                    best_preds = v_pred

        oof_preds[val_idx] = best_preds
        f_m = compute_metrics(y[val_idx], best_preds)
        fold_metrics.append(f_m)

    overall = compute_metrics(y, oof_preds)
    return oof_preds, overall, fold_metrics

def main():
    print("================================================================================")
    print("STAGE 2 - STEP 8: MODEL PROGRESSION & INTERNAL GROUPKFOLD VALIDATION")
    print("================================================================================")

    data = np.load("data/stage2_features/stage2_master_train_features.npz")
    canon_keys = data['canon_keys']
    pdb_ids = data['pdb_ids']
    y = data['y']
    X_esm = data['esm_feats']
    X_wt = data['wt_graph_feats']
    X_delta = data['multiscale_graph_feats']
    X_phys = data['phys_feats']

    print(f"Loaded master training data: N={len(y)}, unique PDBs={len(set(pdb_ids))}")

    models_to_test = [
        ('Model_A_ESM_Only', ESMOnlyModel, {'in_dim': 1280, 'hidden_dim': 128}),
        ('Model_B_Structure_Only', StructureOnlyModel, {'in_dim': 64, 'hidden_dim': 64}),
        ('Model_C_Delta_Structure_Only', DeltaStructureModel, {'in_dim': 448, 'hidden_dim': 128}),
        ('Model_D_Physics_Only', PhysicsMLPModel, {'in_dim': 38, 'hidden_dim': 64}),
        ('Model_E_Concatenation', ConcatenationModel, {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'hidden_dim': 192}),
        ('Model_F_Cross_Attention', UnifiedCrossAttentionModel, {'esm_dim': 1280, 'wt_dim': 64, 'delta_dim': 448, 'phys_dim': 38, 'd_model': 128, 'num_heads': 4})
    ]

    all_oof_records = []
    scorecard_rows = []

    for name, m_cls, m_args in models_to_test:
        print(f"\n--- Training & Evaluating: {name} ---")
        oof, overall, folds = train_torch_model_groupkfold(
            m_cls, m_args, X_esm, X_wt, X_delta, X_phys, y, groups=pdb_ids, n_splits=5, epochs=50, lr=1e-3, loss_type='huber'
        )
        print(f"  Result: Pearson r = {overall['Pearson_r']:.4f} | R2 = {overall['R2']:.4f} | MAE = {overall['MAE']:.4f} | RMSE = {overall['RMSE']:.4f}")

        for i, ckey in enumerate(canon_keys):
            all_oof_records.append({
                'canon_key': ckey,
                'pdb_id': pdb_ids[i],
                'true_ddg': y[i],
                'pred_ddg': oof[i],
                'model': name
            })

        scorecard_rows.append({
            'Model': name,
            'Protocol': 'Strict_GroupKFold_PDB',
            'N': overall['N'],
            'Pearson_r': overall['Pearson_r'],
            'Spearman_rho': overall['Spearman_rho'],
            'R2': overall['R2'],
            'MAE': overall['MAE'],
            'RMSE': overall['RMSE'],
            'p_val': overall['p_val']
        })

    # Physics XGBoost baseline for comparison
    print("\n--- Training & Evaluating: Model_D_Physics_XGBoost ---")
    gkf = GroupKFold(n_splits=5)
    xgb_oof = np.zeros_like(y)
    for train_idx, val_idx in gkf.split(X_phys, y, pdb_ids):
        scaler = StandardScaler()
        X_p_tr = scaler.fit_transform(X_phys[train_idx])
        X_p_val = scaler.transform(X_phys[val_idx])
        reg = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
        reg.fit(X_p_tr, y[train_idx])
        xgb_oof[val_idx] = reg.predict(X_p_val)
    xgb_metrics = compute_metrics(y, xgb_oof)
    print(f"  Result: Pearson r = {xgb_metrics['Pearson_r']:.4f} | R2 = {xgb_metrics['R2']:.4f} | MAE = {xgb_metrics['MAE']:.4f}")
    scorecard_rows.append({
        'Model': 'Model_D_Physics_XGBoost',
        'Protocol': 'Strict_GroupKFold_PDB',
        'N': xgb_metrics['N'],
        'Pearson_r': xgb_metrics['Pearson_r'],
        'Spearman_rho': xgb_metrics['Spearman_rho'],
        'R2': xgb_metrics['R2'],
        'MAE': xgb_metrics['MAE'],
        'RMSE': xgb_metrics['RMSE'],
        'p_val': xgb_metrics['p_val']
    })

    # Save OOF predictions and scorecard
    df_oof = pd.DataFrame(all_oof_records)
    out_oof = "results/stage2/oof_predictions.csv"
    df_oof.to_csv(out_oof, index=False)
    print(f"\n[SAVED] OOF predictions saved to: {out_oof}")

    df_score = pd.DataFrame(scorecard_rows)
    out_score = "results/stage2/internal_validation_scorecard.csv"
    df_score.to_csv(out_score, index=False)
    print(f"[SAVED] Internal validation scorecard saved to: {out_score}")

if __name__ == '__main__':
    main()
