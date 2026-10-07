"""
006_structural_tail_specialist.py
Stage 25 Script 006: Tail-Specialist Hurdle Modeling for Structural Perturbation

Section 11 Requirements:
- Investigate whether the largest structural errors dominate R².
- Using ONLY training OOF residuals:
  * Learn a hurdle model:
    P(high-deformation regime | x) * E[y | high deformation] + (1 - P) * E[y | normal]
- High-deformation threshold identified strictly from training fold (e.g. 75th percentile / > 1.5 Å)
- All evaluation strictly in original physical Å units
- Evaluated under Unseen-Family Grouped CV and WT-Complex Grouped CV
- Metrics: R², RMSE, MAE, Pearson r, and Tail SSE (|y| >= 2.0 Å)
- Output: results/stage25/STAGE25_STRUCTURAL_TAIL_SPECIALIST.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage25"

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp)) if np.var(yt) > 1e-8 else 0.0
    pr, _ = pearsonr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)
    sr, _ = spearmanr(yt, yp) if np.std(yp) > 1e-6 and np.std(yt) > 1e-6 else (0.0, 1.0)

    # Tail SSE for |y| >= 2.0 A
    tail_mask = yt >= 2.0
    tail_sse = float(np.sum((yt[tail_mask] - yp[tail_mask]) ** 2)) if np.sum(tail_mask) > 0 else 0.0

    return {
        'MAE': round(mae, 4),
        'RMSE': round(rmse, 4),
        'R2': round(r2, 4),
        'Pearson_r': round(float(pr), 4),
        'Spearman_rho': round(float(sr), 4),
        'Tail_SSE': round(tail_sse, 4)
    }

def main():
    print("=" * 80)
    print("STAGE 25 - SCRIPT 006: STRUCTURAL TAIL-SPECIALIST HURDLE BENCHMARK")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    oof_p = PROJECT_ROOT / "results" / "stage24" / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(oof_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    feature_cols = [c for c in df.columns if c.startswith('regime_') or c.startswith('fam_pred_') or c.startswith('fam_sigma_') or c.startswith('fam_disagree_')]

    protocols = [
        ("Unseen_Family_Grouped_CV", df['protein_family'].values, 'fam'),
        ("WT_Complex_Grouped_CV", df['WT_PDB'].values, 'wt')
    ]

    results = []

    for proto_name, groups, prefix in protocols:
        print(f"\n--- Protocol: {proto_name} ---")

        base_pred = df[f'{prefix}_pred_v0'].values
        m_base = compute_metrics(y_true, base_pred)
        print(f"  V0 Baseline Reference          | R²: {m_base['R2']:+.4f} | MAE: {m_base['MAE']:.4f} Å | Tail SSE: {m_base['Tail_SSE']:.2f}")

        results.append({
            'protocol': proto_name,
            'model_name': 'Model_V0_Baseline',
            'N': N,
            'MAE': m_base['MAE'], 'RMSE': m_base['RMSE'], 'R2': m_base['R2'],
            'Pearson_r': m_base['Pearson_r'], 'Spearman_rho': m_base['Spearman_rho'],
            'Tail_SSE': m_base['Tail_SSE'],
            'Delta_R2_vs_Base': 0.0
        })

        pred_hurdle_gbdt = np.zeros(N)
        pred_hurdle_smooth = np.zeros(N)

        gkf = GroupKFold(n_splits=5)

        for train_idx, test_idx in gkf.split(df, y_true, groups):
            X_tr, y_tr = df.iloc[train_idx][feature_cols].values, y_true[train_idx]
            X_te = df.iloc[test_idx][feature_cols].values

            scaler = StandardScaler()
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            # Define high-tail threshold dynamically from training fold
            tail_thresh = np.percentile(y_tr, 75)
            y_tail_binary_tr = (y_tr >= tail_thresh).astype(int)

            # Model 1: Classifier for P(high deformation | x)
            clf_tail = HistGradientBoostingClassifier(max_depth=3, max_iter=40, random_state=42)
            clf_tail.fit(X_tr_s, y_tail_binary_tr)
            p_tail_te = clf_tail.predict_proba(X_te_s)[:, 1]

            # Model 2: Specialist for normal regime
            normal_mask_tr = (y_tail_binary_tr == 0)
            m_norm = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
            m_norm.fit(X_tr_s[normal_mask_tr], y_tr[normal_mask_tr])
            pred_norm_te = m_norm.predict(X_te_s)

            # Model 3: Specialist for high tail regime
            tail_mask_tr = (y_tail_binary_tr == 1)
            m_tail = HistGradientBoostingRegressor(max_depth=3, max_iter=40, random_state=42)
            m_tail.fit(X_tr_s[tail_mask_tr], y_tr[tail_mask_tr])
            pred_tail_te = m_tail.predict(X_te_s)

            # Combined hurdle expectation:
            # E[y] = P(tail) * E[y | tail] + (1 - P(tail)) * E[y | normal]
            pred_hurdle_gbdt[test_idx] = p_tail_te * pred_tail_te + (1.0 - p_tail_te) * pred_norm_te

            # Smooth hurdle blend with base expert V0:
            p_base_te = df.iloc[test_idx][f'{prefix}_pred_v0'].values
            pred_hurdle_smooth[test_idx] = 0.5 * p_base_te + 0.5 * pred_hurdle_gbdt[test_idx]

        models = [
            ("Tail_Specialist_Hurdle_GBDT", pred_hurdle_gbdt),
            ("Tail_Specialist_Smooth_Blend", pred_hurdle_smooth)
        ]

        for m_name, p_arr in models:
            m = compute_metrics(y_true, p_arr)
            dr2 = round(m['R2'] - m_base['R2'], 4)
            print(f"  {m_name:32s} | R²: {m['R2']:+.4f} (Δ {dr2:+.4f}) | MAE: {m['MAE']:.4f} Å | Tail SSE: {m['Tail_SSE']:.2f}")
            results.append({
                'protocol': proto_name,
                'model_name': m_name,
                'N': N,
                'MAE': m['MAE'], 'RMSE': m['RMSE'], 'R2': m['R2'],
                'Pearson_r': m['Pearson_r'], 'Spearman_rho': m['Spearman_rho'],
                'Tail_SSE': m['Tail_SSE'],
                'Delta_R2_vs_Base': dr2
            })

    df_out = pd.DataFrame(results)
    out_csv = RESULTS_DIR / "STAGE25_STRUCTURAL_TAIL_SPECIALIST.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved tail specialist benchmark to {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
