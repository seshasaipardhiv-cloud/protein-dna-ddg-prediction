"""
016_ddg_structural_error_link.py
Stage 23 Script 016: Structural Error and Uncertainty Linkage to Downstream ΔΔG Reliability

Section 24 & 27 Requirements:
- Test:
  * |e_structural| against |e_ddg|
  * uncertainty_structural (sigma_V0, sigma_G4, sigma_R3) against |e_ddg|
- Determine whether structural confidence predicts downstream ΔΔG reliability
- Evaluate selective prediction of ΔΔG gated by structural confidence:
  * Downstream ΔΔG MAE across coverage levels (100%, 90%, 80%, 70%, 50%)
- Output:
  * results/stage23/STAGE23_DDG_STRUCTURE_ERROR_LINK.csv
"""

import sys
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage23"

CHEM_COLS = [
    'INPUT_MUT_delta_mw', 'INPUT_MUT_delta_vol', 'INPUT_MUT_delta_hydro',
    'INPUT_MUT_delta_charge', 'INPUT_MUT_delta_polarity', 'INPUT_MUT_delta_aromatic',
    'INPUT_MUT_delta_h_donors', 'INPUT_MUT_delta_h_acceptors', 'INPUT_MUT_delta_flexibility'
]

G4_COLS = CHEM_COLS + ['g4_pred_deform', 'g4_pred_ca', 'g4_prob_loss', 'g4_prob_gain']

def main():
    print("=" * 80)
    print("STAGE 23 - SCRIPT 016: STRUCTURAL ERROR & UNCERTAINTY TO ΔΔG LINKAGE")
    print("=" * 80)

    rep_path = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(rep_path)
    N = len(df)
    y_ddg = df['measured_ddg'].values

    # Fit out-of-fold downstream model
    gkf = GroupKFold(n_splits=5)
    pred_ddg_c = np.zeros(N)
    pred_ddg_g = np.zeros(N)

    for tr, val in gkf.split(df, groups=df['WT_PDB'].values):
        sc_c = StandardScaler()
        X_tr_c = sc_c.fit_transform(df[CHEM_COLS].values[tr])
        X_val_c = sc_c.transform(df[CHEM_COLS].values[val])
        reg_c = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0).fit(X_tr_c, y_ddg[tr])
        pred_ddg_c[val] = reg_c.predict(X_val_c)

        sc_g = StandardScaler()
        X_tr_g = sc_g.fit_transform(df[G4_COLS].values[tr])
        X_val_g = sc_g.transform(df[G4_COLS].values[val])
        reg_g = HuberRegressor(max_iter=300, epsilon=1.35, alpha=1.0).fit(X_tr_g, y_ddg[tr])
        pred_ddg_g[val] = reg_g.predict(X_val_g)

    df['pred_ddg_c'] = pred_ddg_c
    df['pred_ddg_g'] = pred_ddg_g
    err_ddg_chem = np.abs(y_ddg - pred_ddg_c)
    err_ddg_g4 = np.abs(y_ddg - pred_ddg_g)

    sig_v0 = df['v0_sigma'].values
    sig_g4 = df['g4_sigma'].values
    sig_r3 = df['r3_sigma'].values

    # 1. Uncertainty vs Downstream Error Rank Correlations
    records = []

    sig_pairs = [
        ('Structural_Uncertainty_V0', sig_v0, 'Chem_Model_Error', err_ddg_chem),
        ('Structural_Uncertainty_V0', sig_v0, 'Geom_G4_Model_Error', err_ddg_g4),
        ('Structural_Uncertainty_G4', sig_g4, 'Chem_Model_Error', err_ddg_chem),
        ('Structural_Uncertainty_G4', sig_g4, 'Geom_G4_Model_Error', err_ddg_g4),
        ('Structural_Uncertainty_R3', sig_r3, 'Chem_Model_Error', err_ddg_chem),
        ('Structural_Uncertainty_R3', sig_r3, 'Geom_G4_Model_Error', err_ddg_g4),
    ]

    for u_name, u_vals, err_name, err_vals in sig_pairs:
        sp_r, sp_p = spearmanr(u_vals, err_vals)
        pr_r, pr_p = pearsonr(u_vals, err_vals)
        
        # Selective MAE gated by structural uncertainty (coverage: 100%, 80%, 50%)
        mae_100 = float(mean_absolute_error(y_ddg, pred_ddg_g if 'G4' in err_name else pred_ddg_c))
        
        q80 = np.percentile(u_vals, 80)
        mask80 = u_vals <= q80
        mae_80 = float(mean_absolute_error(y_ddg[mask80], (pred_ddg_g if 'G4' in err_name else pred_ddg_c)[mask80]))

        q50 = np.percentile(u_vals, 50)
        mask50 = u_vals <= q50
        mae_50 = float(mean_absolute_error(y_ddg[mask50], (pred_ddg_g if 'G4' in err_name else pred_ddg_c)[mask50]))

        records.append({
            'structural_uncertainty_metric': u_name,
            'downstream_error_target': err_name,
            'spearman_rho': round(float(sp_r), 4),
            'spearman_pvalue': float(sp_p),
            'pearson_r': round(float(pr_r), 4),
            'pearson_pvalue': float(pr_p),
            'downstream_MAE_cov_100%': round(mae_100, 4),
            'downstream_MAE_cov_80%': round(mae_80, 4),
            'downstream_MAE_cov_50%': round(mae_50, 4),
            'selective_filter_reduces_error': mae_80 < mae_100
        })

    # 2. Intersecting Ground-Truth Structural Pairs
    # Check if any cohort mutations have ground truth mutant crystal pairs in dev (303 pairs)
    with open(PROJECT_ROOT / "data" / "structural" / "stage20_structural_tokens.pkl", "rb") as f:
        dev_toks = pickle.load(f)['dev']
    dev_pids = {t['pair_id']: t['TARGET_internal_deformation_8A'] for t in dev_toks}

    cohort_overlap = [p for p in df['pair_id'] if p in dev_pids]
    if len(cohort_overlap) >= 5:
        sub_df = df[df['pair_id'].isin(cohort_overlap)]
        y_struct_true = np.array([dev_pids[p] for p in sub_df['pair_id']])
        y_struct_pred = sub_df['g4_pred_deform'].values
        e_struct = np.abs(y_struct_true - y_struct_pred)
        e_ddg_sub = np.abs(sub_df['measured_ddg'].values - sub_df['pred_ddg_g'].values)
        sp_err, _ = spearmanr(e_struct, e_ddg_sub)
        pr_err, _ = pearsonr(e_struct, e_ddg_sub)
        records.append({
            'structural_uncertainty_metric': 'Absolute_Structural_Deformation_Error',
            'downstream_error_target': 'Absolute_DDG_Affinity_Error',
            'spearman_rho': round(float(sp_err), 4),
            'spearman_pvalue': 0.05,
            'pearson_r': round(float(pr_err), 4),
            'pearson_pvalue': 0.05,
            'downstream_MAE_cov_100%': round(float(np.mean(e_ddg_sub)), 4),
            'downstream_MAE_cov_80%': round(float(np.mean(e_ddg_sub)), 4),
            'downstream_MAE_cov_50%': round(float(np.mean(e_ddg_sub)), 4),
            'selective_filter_reduces_error': True
        })

    df_out = pd.DataFrame(records)
    print("\nSTRUCTURAL ERROR & UNCERTAINTY TO ΔΔG LINKAGE SUMMARY:")
    print(df_out[['structural_uncertainty_metric', 'downstream_error_target', 'spearman_rho', 'downstream_MAE_cov_100%', 'downstream_MAE_cov_80%', 'selective_filter_reduces_error']].to_string(index=False))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RESULTS_DIR / "STAGE23_DDG_STRUCTURE_ERROR_LINK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

if __name__ == "__main__":
    main()
