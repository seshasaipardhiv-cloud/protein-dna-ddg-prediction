"""
016_ddg_loss_comparison.py
Stage 25 Script 016: Controlled Loss Objective Comparison for Affinity Regression

Section 21 Requirements:
- Controlled comparison of 8 loss objectives:
  1. MSE (Standard Squared Error)
  2. Huber Loss (Robust Linear-Quadratic)
  3. MAE (L1 Absolute Error)
  4. Huber + Correlation Loss (Penalty: 1 - r)
  5. Huber + Rank Loss (Margin ranking penalty on pairs)
  6. MSE + Rank Loss
  7. Huber + Heteroscedastic Gaussian NLL
  8. Huber + Rank + Gaussian NLL Composite Loss
- Evaluated under 5-Fold WT-Complex CV
- Metrics: R², MAE, RMSE, Pearson r, Spearman rho, Calibration slope, Intercept
- Output: results/stage25/STAGE25_DDG_LOSS_COMPARISON.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]
STRUCT_COLS = ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain', 'g4_sigma']

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)

    # Calibration slope & intercept
    if np.var(yp) > 1e-6:
        poly = np.polyfit(yp, yt, deg=1)
        slope, intercept = float(poly[0]), float(poly[1])
    else:
        slope, intercept = 0.0, float(np.mean(yt))

    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4),
        'Calibration_Slope': round(slope, 4),
        'Calibration_Intercept': round(intercept, 4)
    }

class LossNet(nn.Module):
    def __init__(self, in_features, has_var=False):
        super().__init__()
        self.has_var = has_var
        self.fc = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 16),
            nn.SiLU()
        )
        self.mu_head = nn.Linear(16, 1)
        if has_var:
            self.log_var_head = nn.Linear(16, 1)

    def forward(self, x):
        h = self.fc(x)
        mu = self.mu_head(h)
        if self.has_var:
            log_var = torch.clamp(self.log_var_head(h), -3.0, 3.0)
            return mu, log_var
        return mu

def train_eval_loss_model(df, loss_type, feature_cols, N):
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values
    oof_pred = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        df_tr = df.iloc[train_idx].copy().reset_index(drop=True)
        df_te = df.iloc[test_idx].copy().reset_index(drop=True)

        X_tr = df_tr[feature_cols].values
        y_tr = df_tr['measured_ddg'].values
        X_te = df_te[feature_cols].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        has_var = ('nll' in loss_type.lower())
        torch.manual_seed(42)
        model = LossNet(in_features=len(feature_cols), has_var=has_var)
        opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)

        x_t = torch.tensor(X_tr_s, dtype=torch.float32)
        y_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

        # Pair indices for ranking
        pair_i, pair_j, pair_sign = [], [], []
        for _, grp in df_tr.groupby('WT_PDB'):
            indices = grp.index.values
            y_vals = grp['measured_ddg'].values
            n_vals = len(indices)
            for i in range(n_vals):
                for j in range(i + 1, n_vals):
                    if y_vals[i] != y_vals[j]:
                        pair_i.append(indices[i])
                        pair_j.append(indices[j])
                        pair_sign.append(1.0 if y_vals[i] > y_vals[j] else -1.0)

        has_pairs = len(pair_i) > 0
        huber_fn = nn.HuberLoss(delta=1.35)
        mse_fn = nn.MSELoss()
        mae_fn = nn.L1Loss()
        rank_fn = nn.MarginRankingLoss(margin=0.2)

        model.train()
        for epoch in range(60):
            opt.zero_grad()
            if has_var:
                mu, log_var = model(x_t)
                pred_mu = mu
            else:
                pred_mu = model(x_t)

            if loss_type == '1_MSE':
                loss = mse_fn(pred_mu, y_t)
            elif loss_type == '2_Huber':
                loss = huber_fn(pred_mu, y_t)
            elif loss_type == '3_MAE':
                loss = mae_fn(pred_mu, y_t)
            elif loss_type == '4_Huber_Correlation':
                l_huber = huber_fn(pred_mu, y_t)
                # Pearson correlation penalty
                vx = pred_mu - torch.mean(pred_mu)
                vy = y_t - torch.mean(y_t)
                cost_corr = 1.0 - torch.sum(vx * vy) / (torch.sqrt(torch.sum(vx ** 2) + 1e-6) * torch.sqrt(torch.sum(vy ** 2) + 1e-6))
                loss = l_huber + 0.3 * cost_corr
            elif loss_type == '5_Huber_Rank':
                l_huber = huber_fn(pred_mu, y_t)
                if has_pairs:
                    pi = pred_mu[pair_i]
                    pj = pred_mu[pair_j]
                    ps = torch.tensor(pair_sign, dtype=torch.float32).unsqueeze(1)
                    l_rank = rank_fn(pi, pj, ps)
                    loss = l_huber + 0.2 * l_rank
                else:
                    loss = l_huber
            elif loss_type == '6_MSE_Rank':
                l_mse = mse_fn(pred_mu, y_t)
                if has_pairs:
                    pi = pred_mu[pair_i]
                    pj = pred_mu[pair_j]
                    ps = torch.tensor(pair_sign, dtype=torch.float32).unsqueeze(1)
                    l_rank = rank_fn(pi, pj, ps)
                    loss = l_mse + 0.2 * l_rank
                else:
                    loss = l_mse
            elif loss_type == '7_Huber_NLL':
                var = torch.exp(log_var)
                l_nll = torch.mean(0.5 * log_var + 0.5 * ((y_t - mu) ** 2) / (var + 1e-6))
                l_huber = huber_fn(mu, y_t)
                loss = 0.5 * l_huber + 0.5 * l_nll
            elif loss_type == '8_Huber_Rank_NLL_Composite':
                var = torch.exp(log_var)
                l_nll = torch.mean(0.5 * log_var + 0.5 * ((y_t - mu) ** 2) / (var + 1e-6))
                l_huber = huber_fn(mu, y_t)
                l_rank = torch.tensor(0.0)
                if has_pairs:
                    pi = mu[pair_i]
                    pj = mu[pair_j]
                    ps = torch.tensor(pair_sign, dtype=torch.float32).unsqueeze(1)
                    l_rank = rank_fn(pi, pj, ps)
                loss = 0.4 * l_huber + 0.4 * l_nll + 0.2 * l_rank
            else:
                loss = huber_fn(pred_mu, y_t)

            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            x_te_t = torch.tensor(X_te_s, dtype=torch.float32)
            if has_var:
                mu_te, _ = model(x_te_t)
                pred_te = mu_te.squeeze().numpy()
            else:
                pred_te = model(x_te_t).squeeze().numpy()
            oof_pred[test_idx] = pred_te

    return oof_pred

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 016: CONTROLLED LOSS OBJECTIVE COMPARISON")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p).reset_index(drop=True)
    N = len(df)
    y_true = df['measured_ddg'].values

    feature_cols = CHEM_COLS + STRUCT_COLS

    loss_types = [
        '1_MSE',
        '2_Huber',
        '3_MAE',
        '4_Huber_Correlation',
        '5_Huber_Rank',
        '6_MSE_Rank',
        '7_Huber_NLL',
        '8_Huber_Rank_NLL_Composite'
    ]

    results = []

    for lt in loss_types:
        oof_p = train_eval_loss_model(df, lt, feature_cols, N)
        m = compute_metrics(y_true, oof_p)
        print(f"  {lt:30s} | R²: {m['R2']:+.4f} | MAE: {m['MAE']:.4f} kcal/mol | RMSE: {m['RMSE']:.4f} | Pearson: {m['Pearson_r']:+.4f} | Slope: {m['Calibration_Slope']:.3f}")
        results.append({
            'loss_objective': lt,
            'N': N,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'Calibration_Slope': m['Calibration_Slope'],
            'Calibration_Intercept': m['Calibration_Intercept']
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_LOSS_COMPARISON.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved loss comparison benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
