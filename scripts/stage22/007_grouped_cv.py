"""
007_grouped_cv.py
Stage 22 Script 007: Comprehensive Grouped Cross-Validation (Six Structural Systems S0-S5)

Section 9, 10, 11 Requirements:
Compare Six Structural Systems:
- S0: Specialist V0 only (Structure-ViT Small-A)
- S1: Specialist G4 only (GeometryAwareViT Small-A)
- S2: Specialist H5 only (HistGradientBoosting)
- S3: Equal ensemble (R0 uniform mixing)
- S4: Learned regime-aware router (R3 gradient boosting router)
- S5: Uncertainty-aware router (U2 joint regime + uncertainty router)

Primary Test: Family-Grouped Cross-Validation (Primary promotion gate: Family R^2 > V0)
Secondary Test: WT-Complex Held-Out Cross-Validation
Reports per fold: MAE, RMSE, R^2, Pearson r, Spearman rho, fold variance.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage22"

def compute_metrics(y_true, y_pred):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {'MAE': np.nan, 'RMSE': np.nan, 'R2': np.nan, 'Pearson_r': np.nan, 'Spearman_rho': np.nan}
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
    print("STAGE 22 - SCRIPT 007: GROUPED CROSS-VALIDATION (SYSTEMS S0 TO S5)")
    print("=" * 80)

    regime_p = PROJECT_ROOT / "data" / "structural" / "stage22_regime_descriptors.parquet"
    oof_p = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"

    df_regime = pd.read_parquet(regime_p)
    df_oof = pd.read_parquet(oof_p)

    feature_cols = [c for c in df_regime.columns if c.startswith('regime_')]
    X_regime = df_regime[feature_cols].values
    y_true = df_oof['target_deformation'].values
    N = len(df_oof)

    # 1. Family-Grouped CV (Primary)
    gkf_fam = GroupKFold(n_splits=5)
    splits_fam = list(gkf_fam.split(df_regime, groups=df_regime['protein_family']))

    # 2. WT-Complex CV (Secondary)
    gkf_wt = GroupKFold(n_splits=5)
    splits_wt = list(gkf_wt.split(df_regime, groups=df_regime['WT_PDB']))

    schemes = [
        ('Family_Grouped_CV', splits_fam, 'oof_fam', 'sigma_fam'),
        ('WT_Complex_CV', splits_wt, 'oof_wt', 'sigma_wt')
    ]

    summary_rows = []

    for scheme_name, splits, oof_prefix, sig_prefix in schemes:
        print(f"\n================================================================================")
        print(f"EVALUATION SCHEME: {scheme_name}")
        print(f"================================================================================")

        s_preds = np.column_stack([
            df_oof[f'{oof_prefix}_v0'].values,
            df_oof[f'{oof_prefix}_g4'].values,
            df_oof[f'{oof_prefix}_h5'].values
        ])
        sigmas = np.column_stack([
            df_oof[f'{sig_prefix}_v0'].values,
            df_oof[f'{sig_prefix}_g4'].values,
            df_oof[f'{sig_prefix}_h5'].values
        ])
        X_aug = np.hstack([X_regime, sigmas])

        # Generate Out-Of-Fold predictions for each system:
        systems = {
            'S0_V0_Only': s_preds[:, 0],
            'S1_G4_Only': s_preds[:, 1],
            'S2_H5_Only': s_preds[:, 2],
            'S3_Equal_Ensemble': np.mean(s_preds, axis=1),
            'S4_Regime_Router': np.zeros(N),
            'S5_Uncertainty_Router': np.zeros(N)
        }

        # Train S4 and S5 strictly out-of-fold across splits
        for tr, te in splits:
            errs = np.abs(s_preds[tr] - y_true[tr, None])
            winner = np.argmin(errs, axis=1)

            # S4: Regime Router
            clf_s4 = HistGradientBoostingClassifier(max_iter=40, max_depth=2, l2_regularization=1.0, random_state=42)
            clf_s4.fit(X_regime[tr], winner)
            p_s4 = clf_s4.predict_proba(X_regime[te])
            if p_s4.shape[1] < 3:
                full_p = np.zeros((len(te), 3))
                for i, c in enumerate(clf_s4.classes_):
                    full_p[:, c] = p_s4[:, i]
                p_s4 = full_p / np.maximum(np.sum(full_p, axis=1, keepdims=True), 1e-6)
            systems['S4_Regime_Router'][te] = np.sum(p_s4 * s_preds[te], axis=1)

            # S5: Uncertainty Router
            clf_s5 = HistGradientBoostingClassifier(max_iter=40, max_depth=2, l2_regularization=1.0, random_state=42)
            clf_s5.fit(X_aug[tr], winner)
            p_s5 = clf_s5.predict_proba(X_aug[te])
            if p_s5.shape[1] < 3:
                full_p = np.zeros((len(te), 3))
                for i, c in enumerate(clf_s5.classes_):
                    full_p[:, c] = p_s5[:, i]
                p_s5 = full_p / np.maximum(np.sum(full_p, axis=1, keepdims=True), 1e-6)
            systems['S5_Uncertainty_Router'][te] = np.sum(p_s5 * s_preds[te], axis=1)

        # Evaluate overall and fold variance for each system
        for sys_name, pred_arr in systems.items():
            overall_mets = compute_metrics(y_true, pred_arr)

            fold_r2s = []
            fold_maes = []
            for tr, te in splits:
                f_mets = compute_metrics(y_true[te], pred_arr[te])
                fold_r2s.append(f_mets['R2'])
                fold_maes.append(f_mets['MAE'])

            r2_sd = float(np.std(fold_r2s))
            mae_sd = float(np.std(fold_maes))

            row = {
                'evaluation_scheme': scheme_name,
                'system_name': sys_name,
                'MAE': overall_mets['MAE'],
                'MAE_fold_SD': round(mae_sd, 4),
                'RMSE': overall_mets['RMSE'],
                'R2': overall_mets['R2'],
                'R2_fold_SD': round(r2_sd, 4),
                'Pearson_r': overall_mets['Pearson_r'],
                'Spearman_rho': overall_mets['Spearman_rho']
            }
            summary_rows.append(row)
            print(f"  {sys_name:24s} | MAE={row['MAE']:.4f} (±{mae_sd:.3f}) | R2={row['R2']:+.4f} (±{r2_sd:.3f}) | Pearson={row['Pearson_r']:+.4f} | Spearman={row['Spearman_rho']:+.4f}")

    df_sum = pd.DataFrame(summary_rows)
    out_csv = RESULTS_DIR / "STAGE22_GROUPED_CV_METRICS.csv"
    df_sum.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Comprehensive grouped CV metrics saved to {out_csv}")

if __name__ == '__main__':
    main()
