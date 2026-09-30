"""
Stage 5 - Step 8: Benchmark Freeze & Statistical Significance Evaluation
========================================================================
Performs rigorous evaluation on the untouched 976 benchmark:
  1. Computes strict metrics (R², Pearson r, r², Spearman rho, MAE, RMSE)
  2. Calculates 2,000-sample bootstrap 95% confidence intervals
  3. Conducts paired bootstrap hypothesis tests vs Stage 4 baseline:
     ΔR², ΔMAE, ΔRMSE, ΔPearson with 95% CIs
  4. Stratifies errors across magnitude, charge reversals, and topology

Outputs:
  results/stage5_recovery/FINAL_SCORECARD.csv
  results/stage5_recovery/paired_significance_tests.csv
  results/stage5_recovery/error_stratification.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def bootstrap_metrics(y_true, y_pred, n_boot=2000, seed=42):
    """Computes 95% bootstrap confidence intervals for R², Pearson r, MAE, RMSE."""
    np.random.seed(seed)
    n = len(y_true)
    r2_samples, r_samples, mae_samples, rmse_samples = [], [], [], []

    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]

        sse = np.sum((yt - yp) ** 2)
        sst = np.sum((yt - np.mean(yt)) ** 2)
        r2 = 1.0 - (sse / sst) if sst > 1e-12 else 0.0
        r2_samples.append(r2)

        mae_samples.append(np.mean(np.abs(yt - yp)))
        rmse_samples.append(np.sqrt(np.mean((yt - yp) ** 2)))

        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            r_samples.append(float(np.corrcoef(yt, yp)[0, 1]))
        else:
            r_samples.append(0.0)

    def get_ci(samples):
        return float(np.percentile(samples, 2.5)), float(np.percentile(samples, 97.5))

    return {
        'R2_ci': get_ci(r2_samples),
        'r_ci': get_ci(r_samples),
        'mae_ci': get_ci(mae_samples),
        'rmse_ci': get_ci(rmse_samples)
    }

def paired_bootstrap_test(y_true, y_baseline, y_candidate, n_boot=2000, seed=42):
    """Computes paired bootstrap difference between candidate and baseline."""
    np.random.seed(seed)
    n = len(y_true)
    delta_r2, delta_mae, delta_rmse, delta_r = [], [], [], []

    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt = y_true[idx]
        yp_base = y_baseline[idx]
        yp_cand = y_candidate[idx]

        sst = np.sum((yt - np.mean(yt)) ** 2)
        sse_base = np.sum((yt - yp_base) ** 2)
        sse_cand = np.sum((yt - yp_cand) ** 2)

        r2_base = 1.0 - (sse_base / sst) if sst > 1e-12 else 0.0
        r2_cand = 1.0 - (sse_cand / sst) if sst > 1e-12 else 0.0
        delta_r2.append(r2_cand - r2_base)

        delta_mae.append(np.mean(np.abs(yt - yp_cand)) - np.mean(np.abs(yt - yp_base)))
        delta_rmse.append(np.sqrt(np.mean((yt - yp_cand) ** 2)) - np.sqrt(np.mean((yt - yp_base) ** 2)))

        r_base = float(np.corrcoef(yt, yp_base)[0, 1]) if np.std(yp_base) > 1e-12 else 0.0
        r_cand = float(np.corrcoef(yt, yp_cand)[0, 1]) if np.std(yp_cand) > 1e-12 else 0.0
        delta_r.append(r_cand - r_base)

    def get_diff_stats(diffs):
        mean_d = float(np.mean(diffs))
        low = float(np.percentile(diffs, 2.5))
        high = float(np.percentile(diffs, 97.5))
        # Significant if 95% CI does not span zero
        sig = (low > 0.0) or (high < 0.0)
        return mean_d, low, high, sig

    return {
        'delta_r2': get_diff_stats(delta_r2),
        'delta_mae': get_diff_stats(delta_mae),
        'delta_rmse': get_diff_stats(delta_rmse),
        'delta_r': get_diff_stats(delta_r)
    }

def main():
    print("=" * 80)
    print("STAGE 5 - STEP 8: BENCHMARK FREEZE & STATISTICAL SIGNIFICANCE")
    print("=" * 80)

    out_dir = "results/stage5_recovery"
    stage4_bm_path = "results/stage4_high_r2/benchmark_predictions.parquet"
    stage5_bm_path = os.path.join(out_dir, "stage5_benchmark_predictions.parquet")
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    if not os.path.exists(stage5_bm_path) or not os.path.exists(bm_manifest_path):
        print("Required benchmark prediction files not found. Run 06_training_engine.py first.")
        sys.exit(1)

    df_bm5 = pd.read_parquet(stage5_bm_path)
    df_bm4 = pd.read_parquet(stage4_bm_path)
    df_manifest = pd.read_parquet(bm_manifest_path)

    y_true = df_bm5['y_true'].values
    n_samples = len(y_true)
    assert n_samples == 976, f"Expected 976 benchmark samples, got {n_samples}"

    # Baseline: Stage 4 MOE Ensemble
    y_base_s4 = df_bm4['pred_ensemble'].values

    # Models to evaluate
    model_mapping = {
        'Stage 3 Best RF': ('Stage 3 Best RF', 'S3 215 Features', 'Zero-shot 976', df_bm4['pred_rf_p1'].values),
        'Stage 4 Best MOE': ('Stage 4 Best MOE', 'S4 248 Features + CNN-A', 'Zero-shot 976', df_bm4['pred_ensemble'].values),
        'Stage 4 Best Stacking': ('Stage 4 Best Stacking', 'S4 Stacking (CNN 38.5%)', 'Zero-shot 976', df_bm4['pred_ensemble_stacking'].values),
        'Stage 5 Random Forest': ('Stage 5 RF (Tab+Phys)', 'S5 288 Features (Tab+MultiScale)', 'Zero-shot 976', df_bm5['pred_rf_tab'].values),
        'Stage 5 3D CNN Fusion': ('Stage 5 3D CNN Fusion', 'S5 Features + 3D CNN-A', 'Zero-shot 976', df_bm5['pred_cnn_fusion'].values),
        'Stage 5 Contrastive Fusion': ('Stage 5 Contrastive Fusion', 'S5 Features + Contrastive 64-dim', 'Zero-shot 976', df_bm5['pred_cl_fusion'].values),
        'Stage 5 Full Multimodal Model': ('Stage 5 Full Multimodal Model', 'Tabular + MultiScale + CNN + Contrastive', 'Zero-shot 976', df_bm5['pred_full_fusion'].values),
        'Stage 5 Gated Ensemble': ('Stage 5 Multimodal Gated Ensemble', 'Domain-Invariant Gated Blend', 'Zero-shot 976', df_bm5['pred_stage5_ensemble'].values)
    }

    scorecard_rows = []
    significance_rows = []

    print(f"\nFinal Forensic Scorecard (Frozen 976 Benchmark, N={n_samples}):")
    print("-" * 100)
    print(f"{'Model':34s} | {'r':6s} | {'R²':6s} | {'MAE':6s} | {'RMSE':6s} | {'95% CI R²':17s}")
    print("-" * 100)

    for key, (display_name, rep_name, proto, y_pred) in model_mapping.items():
        m = compute_metrics(y_true, y_pred)
        boot = bootstrap_metrics(y_true, y_pred, n_boot=2000)
        ci_low, ci_high = boot['R2_ci']

        print(f"{display_name:34s} | {m['r']:6.4f} | {m['R2']:6.4f} | {m['mae']:6.4f} | {m['rmse']:6.4f} | [{ci_low:.4f}, {ci_high:.4f}]")

        scorecard_rows.append({
            'model': display_name,
            'training_dataset_version': 'Stage 5 Unified 2026',
            'representation': rep_name,
            'domain_method': 'Domain-Invariant Regularization' if 'Gated' in display_name or 'Full' in display_name else 'Standard',
            'protocol': proto,
            'n': n_samples,
            'Pearson': m['r'],
            'Pearson_r2': m['r2'],
            'R2': m['R2'],
            'MAE': m['mae'],
            'RMSE': m['rmse'],
            'Spearman': m['rho'],
            'R2_CI_low': ci_low,
            'R2_CI_high': ci_high
        })

        # Paired significance vs Stage 4 MOE baseline
        paired = paired_bootstrap_test(y_true, y_base_s4, y_pred, n_boot=2000)
        significance_rows.append({
            'candidate_model': display_name,
            'baseline_model': 'Stage 4 Best MOE',
            'delta_R2': paired['delta_r2'][0],
            'delta_R2_CI_low': paired['delta_r2'][1],
            'delta_R2_CI_high': paired['delta_r2'][2],
            'delta_R2_significant': paired['delta_r2'][3],
            'delta_MAE': paired['delta_mae'][0],
            'delta_MAE_CI_low': paired['delta_mae'][1],
            'delta_MAE_CI_high': paired['delta_mae'][2],
            'delta_MAE_significant': paired['delta_mae'][3],
            'delta_Pearson': paired['delta_r'][0],
            'delta_Pearson_CI_low': paired['delta_r'][1],
            'delta_Pearson_CI_high': paired['delta_r'][2],
            'delta_Pearson_significant': paired['delta_r'][3]
        })

    df_score = pd.DataFrame(scorecard_rows)
    df_sig = pd.DataFrame(significance_rows)
    df_score.to_csv(os.path.join(out_dir, "FINAL_SCORECARD.csv"), index=False)
    df_sig.to_csv(os.path.join(out_dir, "paired_significance_tests.csv"), index=False)
    print("-" * 100)
    print("FINAL_SCORECARD.csv and paired_significance_tests.csv saved.")

    # Error Stratification for Best Stage 5 Model
    y_best = df_bm5['pred_stage5_ensemble'].values
    strat_rows = []

    # Magnitude strata
    strata = [
        ('|ΔΔG| < 0.5 kcal/mol (Near-neutral)', np.abs(y_true) < 0.5),
        ('0.5 <= |ΔΔG| < 1.0 kcal/mol', (np.abs(y_true) >= 0.5) & (np.abs(y_true) < 1.0)),
        ('1.0 <= |ΔΔG| < 2.0 kcal/mol', (np.abs(y_true) >= 1.0) & (np.abs(y_true) < 2.0)),
        ('|ΔΔG| >= 2.0 kcal/mol (Extreme effect)', np.abs(y_true) >= 2.0)
    ]
    for label, mask in strata:
        if np.sum(mask) > 1:
            sm = compute_metrics(y_true[mask], y_best[mask])
            strat_rows.append({'category': 'Magnitude_Strata', 'stratum': label, 'n': int(np.sum(mask)), 'R2': sm['R2'], 'Pearson': sm['r'], 'MAE': sm['mae'], 'RMSE': sm['rmse']})

    # Biophysical & topology strata
    if 'bio_is_charge_flip' in df_manifest.columns:
        cf_mask = (df_manifest['bio_is_charge_flip'].values == 1)
        if np.sum(cf_mask) > 1:
            sm_cf = compute_metrics(y_true[cf_mask], y_best[cf_mask])
            strat_rows.append({'category': 'Biophysical', 'stratum': 'Charge Reversal', 'n': int(np.sum(cf_mask)), 'R2': sm_cf['R2'], 'Pearson': sm_cf['r'], 'MAE': sm_cf['mae'], 'RMSE': sm_cf['rmse']})
            sm_ncf = compute_metrics(y_true[~cf_mask], y_best[~cf_mask])
            strat_rows.append({'category': 'Biophysical', 'stratum': 'Non-Charge-Reversal', 'n': int(np.sum(~cf_mask)), 'R2': sm_ncf['R2'], 'Pearson': sm_ncf['r'], 'MAE': sm_ncf['mae'], 'RMSE': sm_ncf['rmse']})

    if 'topo_is_rim' in df_manifest.columns or 'topo_is_core' in df_manifest.columns:
        inter_mask = (df_manifest['topo_is_rim'].fillna(0).values == 1) | (df_manifest['topo_is_core'].fillna(0).values == 1)
        if np.sum(inter_mask) > 1:
            sm_int = compute_metrics(y_true[inter_mask], y_best[inter_mask])
            strat_rows.append({'category': 'Topology', 'stratum': 'Interface Residue', 'n': int(np.sum(inter_mask)), 'R2': sm_int['R2'], 'Pearson': sm_int['r'], 'MAE': sm_int['mae'], 'RMSE': sm_int['rmse']})
            sm_nint = compute_metrics(y_true[~inter_mask], y_best[~inter_mask])
            strat_rows.append({'category': 'Topology', 'stratum': 'Non-Interface Residue', 'n': int(np.sum(~inter_mask)), 'R2': sm_nint['R2'], 'Pearson': sm_nint['r'], 'MAE': sm_nint['mae'], 'RMSE': sm_nint['rmse']})

    df_strat = pd.DataFrame(strat_rows)
    df_strat.to_csv(os.path.join(out_dir, "error_stratification.csv"), index=False)
    print(f"\nError Stratification saved to: {out_dir}/error_stratification.csv")
    print(df_strat[['category', 'stratum', 'n', 'R2', 'Pearson', 'MAE']].to_string(index=False))
    print("=" * 80)

if __name__ == '__main__':
    main()
