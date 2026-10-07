"""
010_ddg_variance_objective.py
Stage 24 Script 010: Variance- and Correlation-Aware Objectives for ΔΔG Prediction

Section 13 Requirements:
- Optimize the correlation and variance component while retaining calibrated prediction scale:
  1. Squared Error (MSE)
  2. Huber Robust Loss
  3. Correlation-Aware Loss: L_corr = 1.0 - Pearson(y_hat, y)
  4. Combined Huber + Correlation Loss: L = L_Huber + gamma * (1.0 - Pearson(y_hat, y))
  5. Rank-Aware Margin Loss
- Report: R^2, RMSE, MAE, Pearson r, Spearman rho, calibration slope, calibration intercept
- Output: results/stage24/STAGE24_DDG_VARIANCE_OBJECTIVES.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
G4_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain']
ALL_COLS = CHEM_COLS + G4_COLS

def calc_pearson_torch(pred, target):
    p_mean = pred - pred.mean()
    t_mean = target - target.mean()
    p_std = torch.sqrt(torch.sum(p_mean ** 2) + 1e-6)
    t_std = torch.sqrt(torch.sum(t_mean ** 2) + 1e-6)
    r = torch.sum(p_mean * t_mean) / (p_std * t_std)
    return torch.clamp(r, -1.0, 1.0)

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    
    # Calibration slope & intercept: fit yp = a * yt + b
    if np.std(yp) > 1e-6 and np.std(yt) > 1e-6:
        lr = LinearRegression().fit(yt.reshape(-1, 1), yp)
        slope = float(lr.coef_[0])
        intercept = float(lr.intercept_)
    else:
        slope, intercept = 0.0, 0.0

    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4),
        'Calibration_Slope': round(slope, 4),
        'Calibration_Intercept': round(intercept, 4)
    }

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 010: ΔΔG VARIANCE- & CORRELATION-AWARE OBJECTIVES")
    print("=" * 80)

    rep_path = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(rep_path)
    N = len(df)
    y_ddg = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    X_mat = df[ALL_COLS].values
    input_dim = X_mat.shape[1]

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(df, groups=groups))

    objectives = [
        ('1_Squared_Error_MSE', 0.0, 'mse'),
        ('2_Huber_Loss', 0.0, 'huber'),
        ('3_Combined_Huber_Corr_Gamma0.2', 0.2, 'combined'),
        ('4_Combined_Huber_Corr_Gamma0.5', 0.5, 'combined'),
        ('5_Combined_Huber_Corr_Gamma1.0', 1.0, 'combined'),
        ('6_Rank_Margin_Aware', 0.2, 'rank_margin')
    ]

    records = []

    for obj_name, gamma, loss_type in objectives:
        oof_preds = np.zeros(N)

        for fold, (tr, te) in enumerate(splits):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_mat[tr])
            X_te = sc.transform(X_mat[te])

            X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
            y_tr_t = torch.tensor(y_ddg[tr], dtype=torch.float32)
            X_te_t = torch.tensor(X_te, dtype=torch.float32)

            torch.manual_seed(42 + fold)
            model = nn.Sequential(
                nn.Linear(input_dim, 16),
                nn.LayerNorm(16),
                nn.GELU(),
                nn.Linear(16, 1)
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)

            model.train()
            for ep in range(50):
                optimizer.zero_grad()
                pred = model(X_tr_t).squeeze(-1)

                if loss_type == 'mse':
                    loss = F.mse_loss(pred, y_tr_t)
                elif loss_type == 'huber':
                    loss = F.smooth_l1_loss(pred, y_tr_t)
                elif loss_type == 'combined':
                    l_huber = F.smooth_l1_loss(pred, y_tr_t)
                    r_corr = calc_pearson_torch(pred, y_tr_t)
                    loss = l_huber + gamma * (1.0 - r_corr)
                elif loss_type == 'rank_margin':
                    l_huber = F.smooth_l1_loss(pred, y_tr_t)
                    # Sample pairwise margins
                    idx1 = torch.randint(0, len(tr), (100,))
                    idx2 = torch.randint(0, len(tr), (100,))
                    y_diff = torch.sign(y_tr_t[idx1] - y_tr_t[idx2])
                    p_diff = pred[idx1] - pred[idx2]
                    l_rank = torch.mean(torch.clamp(1.0 - y_diff * p_diff, min=0.0))
                    loss = l_huber + gamma * l_rank

                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                oof_preds[te] = model(X_te_t).squeeze(-1).cpu().numpy()

        mets = compute_metrics(y_ddg, oof_preds)
        print(f"  {obj_name:32s} | R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} | RMSE={mets['RMSE']:.4f} | r={mets['Pearson_r']:+.4f} | rho={mets['Spearman_rho']:+.4f} | Slope={mets['Calibration_Slope']:.3f}")

        records.append({
            'objective_name': obj_name,
            'loss_type': loss_type,
            'gamma_correlation': gamma,
            'N': N,
            **mets,
            'Delta_R2_vs_Stage23_Champion': round(mets['R2'] - 0.0590, 4)
        })

    df_res = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_DDG_VARIANCE_OBJECTIVES.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Variance-aware objectives benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
