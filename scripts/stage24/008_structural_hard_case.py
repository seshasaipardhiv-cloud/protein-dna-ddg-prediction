"""
008_structural_hard_case.py
Stage 24 Script 008: Structural Hard-Case Forensic Identification and Specialist Gating

Section 9 Requirements:
- Identify cases responsible for the largest structural errors using TRAINING OOF residuals only:
  * Profile correlation of error |y - y_hat| against:
    - Interface density, DNA distance, burial, charge changes, volume deltas, uncertainty
- Train a learned hard-case detector & gating rule:
  * When hard-case detected by learned classifier, route to robust specialist
- Evaluated strictly out-of-fold across 5-Fold Family-Grouped and WT-Complex CV
- Output: results/stage24/STAGE24_HARD_CASE_ANALYSIS.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, HuberRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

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
    print("STAGE 24 - SCRIPT 008: HARD-CASE IDENTIFICATION & SPECIALIST GATING")
    print("=" * 80)

    dataset_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df = pd.read_parquet(dataset_p)
    N = len(df)
    y_true = df['y_true_deformation'].values

    # Error analysis for V0 on Family-Grouped CV
    err_v0 = np.abs(y_true - df['fam_pred_v0'].values)
    is_hard = (err_v0 > np.percentile(err_v0, 75)).astype(int) # top 25% error

    regime_cols = [c for c in df.columns if c.startswith('regime_')]
    corrs = []
    for c in regime_cols:
        r_sp, _ = spearmanr(df[c].values, err_v0)
        corrs.append({'feature': c, 'spearman_with_error': round(float(r_sp), 4)})
    df_corrs = pd.DataFrame(corrs).sort_values('spearman_with_error', ascending=False)
    print("Top features associated with structural prediction error:")
    print(df_corrs.head(8).to_string(index=False))

    protocols = [
        ('Family_Grouped_CV', 'fam', df['protein_family'].values),
        ('WT_Complex_CV', 'wt', df['WT_PDB'].values)
    ]

    records = []

    for proto_name, prefix, groups in protocols:
        y_base = df[f'{prefix}_pred_v0'].values
        base_mets = compute_metrics(y_true, y_base)

        gkf = GroupKFold(n_splits=5)
        splits = list(gkf.split(df, groups=groups))

        feature_cols = regime_cols + [f'{prefix}_sigma_v0', f'{prefix}_sigma_g4']
        X = df[feature_cols].values

        gated_preds = np.zeros(N)
        hard_count = 0

        for tr, te in splits:
            X_tr, X_te = X[tr], X[te]
            y_tr = y_true[tr]
            yb_tr = y_base[tr]

            # Define hard cases in training fold
            err_tr = np.abs(y_tr - yb_tr)
            hard_thresh = np.percentile(err_tr, 75)
            hard_tr = (err_tr > hard_thresh).astype(int)

            sc = StandardScaler()
            X_tr_sc = sc.fit_transform(X_tr)
            X_te_sc = sc.transform(X_te)

            # 1. Detector: logistic regression predicting if instance is hard
            detector = LogisticRegression(C=1.0, max_iter=300, random_state=42)
            detector.fit(X_tr_sc, hard_tr)
            is_hard_pred = detector.predict(X_te_sc)
            hard_count += np.sum(is_hard_pred)

            # 2. Hard Specialist: robust Huber regressor trained on hard cases + regular cases
            sample_weights = 1.0 + 2.0 * hard_tr
            spec = HuberRegressor(epsilon=1.35, alpha=1.0, max_iter=300)
            spec.fit(X_tr_sc, y_tr, sample_weight=sample_weights)
            spec_pred = spec.predict(X_te_sc)

            # Gating rule: use specialist if hard, else base V0
            te_pred = np.where(is_hard_pred == 1, spec_pred, y_base[te])
            gated_preds[te] = np.maximum(0.0, te_pred)

        mets = compute_metrics(y_true, gated_preds)
        print(f"\n{proto_name:24s} | Base V0 R2={base_mets['R2']:+.4f} -> Hard-Gated R2={mets['R2']:+.4f} | MAE={mets['MAE']:.4f} A | Hard Flagged: {hard_count}/{N}")

        records.append({
            'protocol': proto_name,
            'model': 'Hard_Case_Gated_Specialist',
            'base_R2': base_mets['R2'],
            'gated_R2': mets['R2'],
            'base_MAE': base_mets['MAE'],
            'gated_MAE': mets['MAE'],
            'Pearson_r': mets['Pearson_r'],
            'Delta_R2': round(mets['R2'] - base_mets['R2'], 4),
            'Delta_MAE': round(mets['MAE'] - base_mets['MAE'], 4),
            'hard_cases_flagged': int(hard_count)
        })

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_HARD_CASE_ANALYSIS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Hard-case analysis saved to {out_csv}")

if __name__ == "__main__":
    main()
