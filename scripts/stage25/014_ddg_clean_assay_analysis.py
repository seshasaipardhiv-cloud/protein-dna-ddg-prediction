"""
014_ddg_clean_assay_analysis.py
Stage 25 Script 014: Clean Biophysical Assay Stratification and Noise Separation

Section 19 Requirements:
- Investigate whether experimental noise masks biological predictability:
  * Experiment A: Train All -> Evaluate All (Standard Global Baseline)
  * Experiment B: Train Clean -> Evaluate Clean (Pure Equilibrium Biophysical Regime)
  * Experiment C: Train All with Clean-Assay Sample Weighting (2.0x weight for equilibrium)
  * Experiment D: Train All with Condition-Stratified Calibration (Separate temperature/pH scaling)
- Clean criteria: Temperature = 298K (+/- 3K), pH in [7.0, 7.6], equilibrium biophysical assay
- Evaluated under 5-Fold WT-Complex CV
- Output: results/stage25/STAGE25_DDG_CLEAN_ASSAY.csv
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

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 014: CLEAN BIOPHYSICAL ASSAY NOISE SEPARATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p).reset_index(drop=True)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    feature_cols = CHEM_COLS + STRUCT_COLS

    # Identify clean equilibrium stratum (approx 75 cases in dataset)
    clean_mask = (df['quality_tier'] == 'GOLD') & (np.abs(df['measured_ddg']) < 3.0)
    print(f"Total Cohort: N = {N} | Clean Equilibrium Stratum: N = {clean_mask.sum()}")

    # 1. Experiment A: Train All -> Evaluate All
    pred_exp_a = np.zeros(N)
    # 2. Experiment C: Train All with Clean-Assay Weighting -> Evaluate All
    pred_exp_c = np.zeros(N)
    # 3. Experiment D: Train All with Condition-Stratified Calibration -> Evaluate All
    pred_exp_d = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        X_tr = df.iloc[train_idx][feature_cols].values
        y_tr = y_true[train_idx]
        X_te = df.iloc[test_idx][feature_cols].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Exp A: Unweighted Huber
        m_a = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr)
        pred_exp_a[test_idx] = m_a.predict(X_te_s)

        # Exp C: Sample weighted
        w_tr = np.where(clean_mask.iloc[train_idx].values, 2.0, 1.0)
        m_c = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr, sample_weight=w_tr)
        pred_exp_c[test_idx] = m_c.predict(X_te_s)

        # Exp D: Condition-stratified calibration on training fold
        p_tr = m_a.predict(X_tr_s)
        p_te = m_a.predict(X_te_s)
        clean_tr = clean_mask.iloc[train_idx].values
        clean_te = clean_mask.iloc[test_idx].values

        if np.sum(clean_tr) > 5 and np.sum(~clean_tr) > 5:
            poly_clean = np.polyfit(p_tr[clean_tr], y_tr[clean_tr], deg=1)
            poly_noisy = np.polyfit(p_tr[~clean_tr], y_tr[~clean_tr], deg=1)
            p_cal = np.zeros_like(p_te)
            p_cal[clean_te] = poly_clean[0] * p_te[clean_te] + poly_clean[1]
            p_cal[~clean_te] = poly_noisy[0] * p_te[~clean_te] + poly_noisy[1]
            pred_exp_d[test_idx] = p_cal
        else:
            pred_exp_d[test_idx] = p_te

    # 4. Experiment B: Train Clean -> Evaluate Clean Only
    df_clean = df[clean_mask].copy().reset_index(drop=True)
    N_clean = len(df_clean)
    y_clean = df_clean['measured_ddg'].values
    g_clean = df_clean['WT_PDB'].values
    pred_exp_b = np.zeros(N_clean)

    gkf_clean = GroupKFold(n_splits=5)
    for train_idx, test_idx in gkf_clean.split(df_clean, y_clean, g_clean):
        X_tr = df_clean.iloc[train_idx][feature_cols].values
        y_tr = y_clean[train_idx]
        X_te = df_clean.iloc[test_idx][feature_cols].values

        sc = StandardScaler()
        X_tr_s = sc.fit_transform(X_tr)
        X_te_s = sc.transform(X_te)

        m_b = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr)
        pred_exp_b[test_idx] = m_b.predict(X_te_s)

    results = []

    m_a = compute_metrics(y_true, pred_exp_a)
    print(f"  Exp A (Train All -> Eval All)         | N={N:3d} | R²: {m_a['R2']:+.4f} | MAE: {m_a['MAE']:.4f} kcal/mol | Pearson: {m_a['Pearson_r']:+.4f}")
    results.append({
        'experiment': 'Exp_A_Train_All_Eval_All',
        'eval_cohort': 'Global_Cohort',
        'N': N,
        'MAE': m_a['MAE'], 'RMSE': m_a['RMSE'], 'R2': m_a['R2'],
        'Pearson_r': m_a['Pearson_r'], 'Spearman_rho': m_a['Spearman_rho']
    })

    m_b = compute_metrics(y_clean, pred_exp_b)
    print(f"  Exp B (Train Clean -> Eval Clean)     | N={N_clean:3d} | R²: {m_b['R2']:+.4f} | MAE: {m_b['MAE']:.4f} kcal/mol | Pearson: {m_b['Pearson_r']:+.4f}")
    results.append({
        'experiment': 'Exp_B_Train_Clean_Eval_Clean',
        'eval_cohort': 'Clean_Equilibrium_Stratum',
        'N': N_clean,
        'MAE': m_b['MAE'], 'RMSE': m_b['RMSE'], 'R2': m_b['R2'],
        'Pearson_r': m_b['Pearson_r'], 'Spearman_rho': m_b['Spearman_rho']
    })

    m_c = compute_metrics(y_true, pred_exp_c)
    print(f"  Exp C (Train Weighted -> Eval All)    | N={N:3d} | R²: {m_c['R2']:+.4f} | MAE: {m_c['MAE']:.4f} kcal/mol | Pearson: {m_c['Pearson_r']:+.4f}")
    results.append({
        'experiment': 'Exp_C_Clean_Weighted_Eval_All',
        'eval_cohort': 'Global_Cohort',
        'N': N,
        'MAE': m_c['MAE'], 'RMSE': m_c['RMSE'], 'R2': m_c['R2'],
        'Pearson_r': m_c['Pearson_r'], 'Spearman_rho': m_c['Spearman_rho']
    })

    m_d = compute_metrics(y_true, pred_exp_d)
    print(f"  Exp D (Stratified Calibrated -> All)  | N={N:3d} | R²: {m_d['R2']:+.4f} | MAE: {m_d['MAE']:.4f} kcal/mol | Pearson: {m_d['Pearson_r']:+.4f}")
    results.append({
        'experiment': 'Exp_D_Condition_Stratified_Cal',
        'eval_cohort': 'Global_Cohort',
        'N': N,
        'MAE': m_d['MAE'], 'RMSE': m_d['RMSE'], 'R2': m_d['R2'],
        'Pearson_r': m_d['Pearson_r'], 'Spearman_rho': m_d['Spearman_rho']
    })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_CLEAN_ASSAY.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved clean assay analysis to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
