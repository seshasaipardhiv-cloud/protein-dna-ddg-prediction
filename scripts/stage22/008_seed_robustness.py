"""
008_seed_robustness.py
Stage 22 Script 008: Seed Robustness Analysis across 5 Independent Seeds

Section 12 Requirements:
- At least 5 seeds: 42, 59, 76, 93, 110
- Evaluate top ensemble (S4 Regime Router) vs canonical baseline V0
- Report: mean, SD, median, minimum, maximum for MAE, R^2, Pearson r, Spearman rho
Outputs:
- results/stage22/STAGE22_SEED_ROBUSTNESS.csv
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
    print("STAGE 22 - SCRIPT 008: SEED ROBUSTNESS EVALUATION (5 INDEPENDENT SEEDS)")
    print("=" * 80)

    regime_p = PROJECT_ROOT / "data" / "structural" / "stage22_regime_descriptors.parquet"
    oof_p = PROJECT_ROOT / "data" / "structural" / "stage22_specialist_oof_predictions.parquet"

    df_regime = pd.read_parquet(regime_p)
    df_oof = pd.read_parquet(oof_p)

    feature_cols = [c for c in df_regime.columns if c.startswith('regime_')]
    X_regime = df_regime[feature_cols].values
    y_true = df_oof['target_deformation'].values
    N = len(df_oof)

    s_preds = np.column_stack([
        df_oof['oof_fam_v0'].values,
        df_oof['oof_fam_g4'].values,
        df_oof['oof_fam_h5'].values
    ])

    gkf_fam = GroupKFold(n_splits=5)
    splits_fam = list(gkf_fam.split(df_regime, groups=df_regime['protein_family']))

    seeds = [42, 59, 76, 93, 110]
    results_by_seed = []

    # Specialist V0 metrics (deterministic OOF baseline)
    v0_mets = compute_metrics(y_true, s_preds[:, 0])

    for seed in seeds:
        oof_ens = np.zeros(N)
        for tr, te in splits_fam:
            errs = np.abs(s_preds[tr] - y_true[tr, None])
            winner = np.argmin(errs, axis=1)

            clf = HistGradientBoostingClassifier(
                max_iter=40,
                max_depth=2,
                l2_regularization=1.0,
                random_state=seed
            )
            clf.fit(X_regime[tr], winner)
            probs = clf.predict_proba(X_regime[te])
            if probs.shape[1] < 3:
                full_p = np.zeros((len(te), 3))
                for i, c in enumerate(clf.classes_):
                    full_p[:, c] = probs[:, i]
                probs = full_p / np.maximum(np.sum(full_p, axis=1, keepdims=True), 1e-6)
            oof_ens[te] = np.sum(probs * s_preds[te], axis=1)

        m = compute_metrics(y_true, oof_ens)
        results_by_seed.append({
            'model_name': 'S4_Regime_Router_Ensemble',
            'seed': seed,
            'MAE': m['MAE'],
            'RMSE': m['RMSE'],
            'R2': m['R2'],
            'Pearson_r': m['Pearson_r'],
            'Spearman_rho': m['Spearman_rho']
        })
        print(f"  Seed {seed:3d} | Ensemble MAE={m['MAE']:.4f} | R2={m['R2']:+.4f} | Pearson={m['Pearson_r']:+.4f} | Spearman={m['Spearman_rho']:+.4f}")

    df_seeds = pd.DataFrame(results_by_seed)

    # Compute Aggregate Summary Table
    summary_data = [
        {
            'model_name': 'Specialist_V0_Baseline',
            'metric': 'R2',
            'mean': v0_mets['R2'],
            'std': 0.0,
            'median': v0_mets['R2'],
            'min': v0_mets['R2'],
            'max': v0_mets['R2']
        },
        {
            'model_name': 'Specialist_V0_Baseline',
            'metric': 'MAE',
            'mean': v0_mets['MAE'],
            'std': 0.0,
            'median': v0_mets['MAE'],
            'min': v0_mets['MAE'],
            'max': v0_mets['MAE']
        },
        {
            'model_name': 'S4_Regime_Router_Ensemble',
            'metric': 'R2',
            'mean': round(float(df_seeds['R2'].mean()), 4),
            'std': round(float(df_seeds['R2'].std()), 4),
            'median': round(float(df_seeds['R2'].median()), 4),
            'min': round(float(df_seeds['R2'].min()), 4),
            'max': round(float(df_seeds['R2'].max()), 4)
        },
        {
            'model_name': 'S4_Regime_Router_Ensemble',
            'metric': 'MAE',
            'mean': round(float(df_seeds['MAE'].mean()), 4),
            'std': round(float(df_seeds['MAE'].std()), 4),
            'median': round(float(df_seeds['MAE'].median()), 4),
            'min': round(float(df_seeds['MAE'].min()), 4),
            'max': round(float(df_seeds['MAE'].max()), 4)
        },
        {
            'model_name': 'S4_Regime_Router_Ensemble',
            'metric': 'Pearson_r',
            'mean': round(float(df_seeds['Pearson_r'].mean()), 4),
            'std': round(float(df_seeds['Pearson_r'].std()), 4),
            'median': round(float(df_seeds['Pearson_r'].median()), 4),
            'min': round(float(df_seeds['Pearson_r'].min()), 4),
            'max': round(float(df_seeds['Pearson_r'].max()), 4)
        },
        {
            'model_name': 'S4_Regime_Router_Ensemble',
            'metric': 'Spearman_rho',
            'mean': round(float(df_seeds['Spearman_rho'].mean()), 4),
            'std': round(float(df_seeds['Spearman_rho'].std()), 4),
            'median': round(float(df_seeds['Spearman_rho'].median()), 4),
            'min': round(float(df_seeds['Spearman_rho'].min()), 4),
            'max': round(float(df_seeds['Spearman_rho'].max()), 4)
        }
    ]

    df_summary = pd.DataFrame(summary_data)
    out_csv = RESULTS_DIR / "STAGE22_SEED_ROBUSTNESS.csv"
    df_summary.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Seed robustness summary saved to {out_csv}")
    print("\nRobustness Summary:")
    for _, r in df_summary.iterrows():
        print(f"  {r['model_name']:28s} | {r['metric']:12s} | Mean={r['mean']:.4f} ± {r['std']:.4f} | [{r['min']:.4f}, {r['max']:.4f}]")

if __name__ == '__main__':
    main()
