"""
013_ddg_selective_prediction.py
Stage 25 Script 013: Calibrated Selective Prediction and Confidence Policy for Affinity Modeling

Section 18 Requirements:
- Formalize selective prediction with calibrated abstention policy:
  * Heteroscedastic uncertainty estimation sigma(x)
  * Categorize observations into High, Medium, Low confidence
  * Systematic evaluation across coverage grid:
    Coverage levels: 25%, 40%, 50%, 60%, 75%, 100%
- Metrics at each coverage level:
  * N, MAE, RMSE, R², Pearson r, Spearman rho
- Verify monotonic risk reduction (MAE decreases as confidence threshold tightens)
- Evaluated strictly under 5-Fold WT-Complex Outer CV
- Output: results/stage25/STAGE25_DDG_SELECTIVE_CURVE.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor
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
    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4)
    }

class HeteroscedasticAffinityNet(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 32),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(32, 16),
            nn.SiLU()
        )
        self.mu_head = nn.Linear(16, 1)
        self.log_var_head = nn.Linear(16, 1)

    def forward(self, x):
        h = self.fc(x)
        mu = self.mu_head(h)
        log_var = torch.clamp(self.log_var_head(h), -3.0, 3.0)
        return mu, log_var

def gaussian_nll_loss(mu, log_var, y):
    var = torch.exp(log_var)
    loss = 0.5 * log_var + 0.5 * ((y - mu) ** 2) / (var + 1e-6)
    return torch.mean(loss)

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 013: CALIBRATED SELECTIVE PREDICTION & CONFIDENCE POLICY")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    feature_cols = CHEM_COLS + STRUCT_COLS

    oof_mu = np.zeros(N)
    oof_sigma = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        X_tr = df.iloc[train_idx][feature_cols].values
        y_tr = y_true[train_idx]
        X_te = df.iloc[test_idx][feature_cols].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        torch.manual_seed(42)
        model = HeteroscedasticAffinityNet(in_features=len(feature_cols))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=1e-3)

        x_tr_t = torch.tensor(X_tr_s, dtype=torch.float32)
        y_tr_t = torch.tensor(y_tr, dtype=torch.float32).unsqueeze(1)

        model.train()
        for epoch in range(70):
            optimizer.zero_grad()
            mu, log_var = model(x_tr_t)
            loss = gaussian_nll_loss(mu, log_var, y_tr_t)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            x_te_t = torch.tensor(X_te_s, dtype=torch.float32)
            mu_te, log_var_te = model(x_te_t)
            oof_mu[test_idx] = mu_te.squeeze().numpy()
            oof_sigma[test_idx] = torch.sqrt(torch.exp(log_var_te)).squeeze().numpy()

    df_eval = pd.DataFrame({
        'pair_id': df['pair_id'],
        'WT_PDB': df['WT_PDB'],
        'y_true': y_true,
        'pred_mu': oof_mu,
        'pred_sigma': oof_sigma
    })

    # Confidence categories
    q33 = np.percentile(oof_sigma, 33.3)
    q66 = np.percentile(oof_sigma, 66.7)
    df_eval['confidence_tier'] = np.where(
        oof_sigma <= q33, 'High_Confidence',
        np.where(oof_sigma <= q66, 'Medium_Confidence', 'Low_Confidence')
    )

    # Coverage grid
    coverage_grid = [1.00, 0.75, 0.60, 0.50, 0.40, 0.25]
    results = []

    print(f"\nSelective Prediction Risk-Coverage Curve (Total Cohort N = {N}):")
    prev_mae = 999.0
    monotonic = True

    for cov in coverage_grid:
        cutoff = np.percentile(oof_sigma, cov * 100.0)
        sub_mask = oof_sigma <= cutoff
        sub_df = df_eval[sub_mask]

        n_sub = len(sub_df)
        m = compute_metrics(sub_df['y_true'].values, sub_df['pred_mu'].values)

        if m['MAE'] > prev_mae:
            monotonic = False
        prev_mae = m['MAE']

        print(f"  Coverage {int(cov*100)}% (N = {n_sub:3d}) | Cutoff sigma <= {cutoff:.3f} | MAE: {m['MAE']:.4f} kcal/mol | RMSE: {m['RMSE']:.4f} | R²: {m['R2']:+.4f} | Pearson: {m['Pearson_r']:+.4f}")

        results.append({
            'coverage_fraction': cov,
            'coverage_pct': int(cov * 100),
            'sample_N': n_sub,
            'sigma_threshold': round(float(cutoff), 4),
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'Delta_MAE_vs_Full': round(m['MAE'] - compute_metrics(y_true, oof_mu)['MAE'], 4)
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_SELECTIVE_CURVE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nMonotonic Risk Reduction Verified: {monotonic}")
    print(f"Saved selective prediction curve to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
