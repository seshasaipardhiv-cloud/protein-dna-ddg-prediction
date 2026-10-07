"""
010_ddg_complex_calibration.py
Stage 25 Script 010: Complex-Calibrated Affinity Modeling without Test-Complex Leakage

Section 15 Requirements:
- Learn calibration only from the training complexes:
  * Method A: Global Linear Calibration
  * Method B: Family-Free Hierarchical Shrinkage
  * Method C: Empirical Bayes / James-Stein Partial Pooling
  * Method D: Robust Huber Calibration
- Zero test-complex statistics may influence predictions.
- Evaluated strictly under 5-Fold WT-Complex CV.
- Output: results/stage25/STAGE25_DDG_COMPLEX_CALIBRATION.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import HuberRegressor, Ridge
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
    print("STAGE 25 - SCRIPT 010: COMPLEX-CALIBRATED AFFINITY BENCHMARK")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data_p = PROJECT_ROOT / "data" / "structural" / "stage23_ddg_structural_representations.parquet"
    df = pd.read_parquet(data_p)
    N = len(df)
    y_true = df['measured_ddg'].values
    groups = df['WT_PDB'].values

    feature_cols = CHEM_COLS + STRUCT_COLS

    pred_uncalibrated = np.zeros(N)
    pred_global_cal = np.zeros(N)
    pred_hier_shrink = np.zeros(N)
    pred_james_stein = np.zeros(N)
    pred_robust_cal = np.zeros(N)

    gkf = GroupKFold(n_splits=5)

    for train_idx, test_idx in gkf.split(df, y_true, groups):
        X_tr = df.iloc[train_idx][feature_cols].values
        y_tr = y_true[train_idx]
        X_te = df.iloc[test_idx][feature_cols].values
        tr_complexes = df.iloc[train_idx]['WT_PDB'].values

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        X_te_s = scaler.transform(X_te)

        # Base Model
        base_model = HuberRegressor(epsilon=1.35, alpha=20.0).fit(X_tr_s, y_tr)
        raw_tr = base_model.predict(X_tr_s)
        raw_te = base_model.predict(X_te_s)

        pred_uncalibrated[test_idx] = raw_te

        # Method A: Global Linear Calibration on Training Fold
        # y_hat_cal = a * y_hat + b
        poly = np.polyfit(raw_tr, y_tr, deg=1)
        pred_global_cal[test_idx] = poly[0] * raw_te + poly[1]

        # Method B: Hierarchical Shrinkage on Training Fold
        # Global mean & variance across training complexes
        complex_means = []
        for c in np.unique(tr_complexes):
            c_mask = (tr_complexes == c)
            complex_means.append(np.mean(y_tr[c_mask] - raw_tr[c_mask]))
        global_offset = np.mean(complex_means)
        between_var = np.var(complex_means) + 1e-4
        within_var = np.mean([np.var(y_tr[tr_complexes == c]) for c in np.unique(tr_complexes) if np.sum(tr_complexes == c) > 1] or [1.0])

        shrinkage_factor = between_var / (between_var + within_var / 10.0)
        calibrated_offset = shrinkage_factor * global_offset
        pred_hier_shrink[test_idx] = raw_te + calibrated_offset

        # Method C: James-Stein Partial Pooling
        # Empirical Bayes shrinkage towards global grand mean
        grand_mean = np.mean(y_tr)
        js_shrink = max(0.0, 1.0 - (len(complex_means) - 3) * within_var / (len(y_tr) * max(1e-4, np.var(y_tr))))
        pred_james_stein[test_idx] = js_shrink * raw_te + (1.0 - js_shrink) * grand_mean

        # Method D: Robust Huber Calibration
        huber_cal = HuberRegressor(epsilon=1.2, alpha=1.0).fit(raw_tr[:, None], y_tr)
        pred_robust_cal[test_idx] = huber_cal.predict(raw_te[:, None])

    methods = [
        ("Base_Uncalibrated_Concat", pred_uncalibrated),
        ("Method_A_Global_Linear_Cal", pred_global_cal),
        ("Method_B_Hierarchical_Shrinkage", pred_hier_shrink),
        ("Method_C_James_Stein_Pooling", pred_james_stein),
        ("Method_D_Robust_Huber_Cal", pred_robust_cal)
    ]

    results = []
    base_mae = compute_metrics(y_true, pred_uncalibrated)['MAE']
    base_r2 = compute_metrics(y_true, pred_uncalibrated)['R2']

    for m_name, p_arr in methods:
        m = compute_metrics(y_true, p_arr)
        dr2 = round(m['R2'] - base_r2, 4)
        dmae = round(m['MAE'] - base_mae, 4)
        print(f"  {m_name:32s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} kcal/mol (Δ {dmae:+.4f}) | Pearson: {m['Pearson_r']:+.4f}")
        results.append({
            'calibration_method': m_name,
            'N': N,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho'],
            'Delta_R2_vs_Base': dr2,
            'Delta_MAE_vs_Base': dmae
        })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_DDG_COMPLEX_CALIBRATION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved complex calibration benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
