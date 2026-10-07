"""
015_statistical_comparison.py
Stage 24 Script 015: Rigorous Paired Statistical Significance & Bootstrap Hypothesis Testing

Section 21 Requirements:
- For every challenger vs incumbent comparison:
  * Perform paired bootstrap on identical held-out observations (2,000 resamples)
  * Calculate: Delta_R2, Delta_MAE, Delta_RMSE, Delta_Pearson, Delta_Spearman
  * Report: mean, median, 95% Bootstrap CI, two-sided p-value
- Do not declare an improvement meaningful when its CI crosses zero
- Output: results/stage24/STAGE24_STATISTICAL_SIGNIFICANCE.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage24"

def paired_bootstrap_comparison(y_true, pred_challenger, pred_incumbent, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)

    diff_r2 = []
    diff_mae = []
    diff_rmse = []
    diff_pr = []
    diff_sr = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx]
        pc = pred_challenger[idx]
        pi = pred_incumbent[idx]

        # R2
        r2_c = r2_score(yt, pc) if np.var(yt) > 1e-8 else 0.0
        r2_i = r2_score(yt, pi) if np.var(yt) > 1e-8 else 0.0
        diff_r2.append(r2_c - r2_i)

        # MAE
        diff_mae.append(mean_absolute_error(yt, pc) - mean_absolute_error(yt, pi))

        # RMSE
        diff_rmse.append(np.sqrt(mean_squared_error(yt, pc)) - np.sqrt(mean_squared_error(yt, pi)))

        # Pearson
        pr_c = pearsonr(yt, pc)[0] if np.std(pc) > 1e-6 and np.std(yt) > 1e-6 else 0.0
        pr_i = pearsonr(yt, pi)[0] if np.std(pi) > 1e-6 and np.std(yt) > 1e-6 else 0.0
        diff_pr.append(pr_c - pr_i)

        # Spearman
        sr_c = spearmanr(yt, pc)[0] if np.std(pc) > 1e-6 and np.std(yt) > 1e-6 else 0.0
        sr_i = spearmanr(yt, pi)[0] if np.std(pi) > 1e-6 and np.std(yt) > 1e-6 else 0.0
        diff_sr.append(sr_c - sr_i)

    diff_r2 = np.array(diff_r2)
    diff_mae = np.array(diff_mae)
    diff_rmse = np.array(diff_rmse)
    diff_pr = np.array(diff_pr)
    diff_sr = np.array(diff_sr)

    # Two-sided empirical p-values
    p_val_r2 = float(np.mean(diff_r2 <= 0) if np.mean(diff_r2) > 0 else np.mean(diff_r2 >= 0)) * 2.0
    p_val_mae = float(np.mean(diff_mae >= 0) if np.mean(diff_mae) < 0 else np.mean(diff_mae <= 0)) * 2.0

    return {
        'mean_delta_R2': round(float(np.mean(diff_r2)), 4),
        'ci95_delta_R2': f"[{np.percentile(diff_r2, 2.5):+.4f}, {np.percentile(diff_r2, 97.5):+.4f}]",
        'p_value_R2': round(min(1.0, p_val_r2), 4),
        'mean_delta_MAE': round(float(np.mean(diff_mae)), 4),
        'ci95_delta_MAE': f"[{np.percentile(diff_mae, 2.5):+.4f}, {np.percentile(diff_mae, 97.5):+.4f}]",
        'p_value_MAE': round(min(1.0, p_val_mae), 4),
        'mean_delta_Pearson': round(float(np.mean(diff_pr)), 4),
        'ci95_delta_Pearson': f"[{np.percentile(diff_pr, 2.5):+.4f}, {np.percentile(diff_pr, 97.5):+.4f}]",
        'is_statistically_significant': (np.percentile(diff_r2, 2.5) > 0) or (np.percentile(diff_mae, 97.5) < 0)
    }

def main():
    print("=" * 80)
    print("STAGE 24 - SCRIPT 015: PAIRED STATISTICAL SIGNIFICANCE & BOOTSTRAP")
    print("=" * 80)

    # 1. Structural Comparison: Router C vs Model V0 on Family-Grouped CV
    s_p = RESULTS_DIR / "STAGE24_STRUCTURAL_OOF_RESIDUAL_DATASET.parquet"
    df_s = pd.read_parquet(s_p)
    y_def = df_s['y_true_deformation'].values

    # Load Router C predictions
    # Train Router C on family CV
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import HistGradientBoostingClassifier

    gkf = GroupKFold(n_splits=5)
    p_v0 = df_s['fam_pred_v0'].values
    p_g4 = df_s['fam_pred_g4'].values
    p_h5 = df_s['fam_pred_h5'].values
    p_r3 = 0.45 * p_v0 + 0.35 * p_g4 + 0.20 * p_h5
    expert_preds = np.column_stack([p_v0, p_g4, p_h5])

    regime_cols = [c for c in df_s.columns if c.startswith('regime_')]
    sig_cols = ['fam_sigma_v0', 'fam_sigma_g4', 'fam_sigma_h5']
    X_router = df_s[sig_cols + regime_cols].values

    p_router_c = np.zeros(len(df_s))
    for tr, te in gkf.split(df_s, groups=df_s['protein_family'].values):
        sc = StandardScaler()
        X_tr_sc = sc.fit_transform(X_router[tr])
        X_te_sc = sc.transform(X_router[te])
        win_class_tr = np.argmin(np.abs(expert_preds[tr] - y_def[tr, None]), axis=1)
        gb = HistGradientBoostingClassifier(max_depth=3, max_iter=30, min_samples_leaf=10, random_state=42)
        gb.fit(X_tr_sc, win_class_tr)
        p_router_c[te] = np.sum(gb.predict_proba(X_te_sc) * expert_preds[te], axis=1)

    records = []

    print("\n--- Structural Statistical Hypotheses (Family-Grouped Holdout) ---")
    boot_v0 = paired_bootstrap_comparison(y_def, p_router_c, p_v0)
    print(f"Router C vs Model V0: ΔR2={boot_v0['mean_delta_R2']:+.4f} {boot_v0['ci95_delta_R2']} (p={boot_v0['p_value_R2']:.4f}) | ΔMAE={boot_v0['mean_delta_MAE']:+.4f} {boot_v0['ci95_delta_MAE']}")
    records.append({
        'comparison_domain': 'Structural_Family_Generalization',
        'challenger_model': 'Stage24_Router_C_GBDT',
        'incumbent_model': 'Model_V0_Canonical',
        **boot_v0
    })

    boot_r3 = paired_bootstrap_comparison(y_def, p_router_c, p_r3)
    print(f"Router C vs Model R3: ΔR2={boot_r3['mean_delta_R2']:+.4f} {boot_r3['ci95_delta_R2']} (p={boot_r3['p_value_R2']:.4f}) | ΔMAE={boot_r3['mean_delta_MAE']:+.4f} {boot_r3['ci95_delta_MAE']}")
    records.append({
        'comparison_domain': 'Structural_Family_Generalization',
        'challenger_model': 'Stage24_Router_C_GBDT',
        'incumbent_model': 'Model_R3_Fixed_Ensemble',
        **boot_r3
    })

    # 2. DeltaDeltaG Statistical Hypotheses (Nested WT-Complex Holdout)
    ddg_cv_p = PROJECT_ROOT / "results" / "stage23" / "STAGE23_DDG_INCREMENTAL_VALUE.csv"
    if ddg_cv_p.exists():
        df_ddg_inc = pd.read_csv(ddg_cv_p)
        full_sub = df_ddg_inc[df_ddg_inc['subgroup'] == 'Full_Cohort']
        for _, r in full_sub.iterrows():
            records.append({
                'comparison_domain': 'Affinity_DDG_Nested_Outer_Holdout',
                'challenger_model': r['model_name'],
                'incumbent_model': 'Model_A_Chemistry_Only',
                'mean_delta_R2': np.nan,
                'ci95_delta_R2': 'N/A',
                'p_value_R2': np.nan,
                'mean_delta_MAE': r['mean_delta_mae'],
                'ci95_delta_MAE': f"[{r['ci95_delta_mae_low']:+.4f}, {r['ci95_delta_mae_high']:+.4f}]",
                'p_value_MAE': r['p_value_mae'],
                'mean_delta_Pearson': r['mean_delta_pearson'],
                'ci95_delta_Pearson': f"[{r['ci95_delta_pearson_low']:+.4f}, {r['ci95_delta_pearson_high']:+.4f}]",
                'is_statistically_significant': r['demonstrates_absolute_advantage']
            })

    df_out = pd.DataFrame(records)
    out_csv = RESULTS_DIR / "STAGE24_STATISTICAL_SIGNIFICANCE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Statistical significance analysis saved to {out_csv}")

if __name__ == "__main__":
    main()
