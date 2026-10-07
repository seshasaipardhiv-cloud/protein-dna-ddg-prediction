"""
011_ddg_heteroscedastic.py
Stage 24 Script 011: Heteroscedastic Uncertainty Modeling for ΔΔG Prediction

Section 14 Requirements:
- Build model predicting [mu(x), log_sigma2(x)] using Gaussian Negative Log-Likelihood:
  L_NLL = 0.5 * (exp(-s) * (y - mu)^2 + s)
- Strict out-of-fold evaluation across 5-Fold WT-Complex holdout
- Evaluate whether predicted sigma reliably flags high absolute error:
  * Spearman correlation rho(sigma, |y - mu|)
  * Selective MAE across coverage levels (100%, 80%, 50%)
- Output: results/stage24/STAGE24_DDG_HETEROSCEDASTIC.csv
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

class HeteroscedasticLinearNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc_mu = nn.Linear(input_dim, 1)
        self.fc_logvar = nn.Linear(input_dim, 1)

    def forward(self, x):
        mu = self.fc_mu(x).squeeze(-1)
        logvar = torch.clamp(self.fc_logvar(x).squeeze(-1), min=-4.0, max=4.0)
        return mu, logvar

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

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 011: HETEROSCEDASTIC AFFINITY UNCERTAINTY MODELING")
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

    oof_mu = np.zeros(N)
    oof_sigma = np.zeros(N)

    for fold, (tr, te) in enumerate(splits):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_mat[tr])
        X_te = sc.transform(X_mat[te])

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
        y_tr_t = torch.tensor(y_ddg[tr], dtype=torch.float32)
        X_te_t = torch.tensor(X_te, dtype=torch.float32)

        torch.manual_seed(42 + fold)
        model = HeteroscedasticLinearNet(input_dim)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-2)

        model.train()
        for ep in range(60):
            optimizer.zero_grad()
            mu, logvar = model(X_tr_t)
            # Gaussian NLL
            loss = 0.5 * torch.mean(torch.exp(-logvar) * (y_tr_t - mu)**2 + logvar)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            mu_te, logvar_te = model(X_te_t)
            oof_mu[te] = mu_te.cpu().numpy()
            oof_sigma[te] = torch.sqrt(torch.exp(logvar_te)).cpu().numpy()

    mets = compute_metrics(y_ddg, oof_mu)
    errors = np.abs(y_ddg - oof_mu)
    sp_unc, sp_p = spearmanr(oof_sigma, errors)

    # Selective MAE
    q80 = np.percentile(oof_sigma, 80)
    mae_80 = float(mean_absolute_error(y_ddg[oof_sigma <= q80], oof_mu[oof_sigma <= q80]))

    q50 = np.percentile(oof_sigma, 50)
    mae_50 = float(mean_absolute_error(y_ddg[oof_sigma <= q50], oof_mu[oof_sigma <= q50]))

    print(f"Heteroscedastic Model Performance:")
    print(f"  R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} kcal/mol | RMSE={mets['RMSE']:.4f} | r={mets['Pearson_r']:+.4f}")
    print(f"  Uncertainty-Error Spearman rho: {sp_unc:+.4f} (p={sp_p:.4f})")
    print(f"  Selective MAE @ 80% coverage: {mae_80:.4f} kcal/mol")
    print(f"  Selective MAE @ 50% coverage: {mae_50:.4f} kcal/mol")

    results = [{
        'model_name': 'Heteroscedastic_Gaussian_NLL',
        'N': N,
        **mets,
        'spearman_sigma_error': round(float(sp_unc), 4),
        'spearman_pvalue': float(sp_p),
        'MAE_cov_80%': round(mae_80, 4),
        'MAE_cov_50%': round(mae_50, 4),
        'monotonic_risk_reduction': mae_50 < mets['MAE']
    }]

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE24_DDG_HETEROSCEDASTIC.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Heteroscedastic benchmark saved to {out_csv}")

if __name__ == "__main__":
    main()
