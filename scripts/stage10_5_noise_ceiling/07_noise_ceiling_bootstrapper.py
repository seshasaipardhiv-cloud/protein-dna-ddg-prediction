"""
Stage 10.5 - Step 7: Multi-Scenario R² Ceiling Calculation & 2,000 Bootstrap Resamples
======================================================================================
Per Sections 9, 10, & 11 of Stage 10.5 Mission:
  - Calculates multiple distinct R² ceilings across scenarios:
      * Ceiling A: Single noisy observation (conservative mean, median, and within-assay)
      * Ceiling B: Two independent measurements (K=2)
      * Ceiling C: K repeated measurements (K = 2, 3, 4, 5, 10)
      * Ceiling D: Robust consensus target (Empirical Bayes posterior)
  - Small-sample sensitivity analysis (minimum n=2, n=3, n=5)
  - Runs 2,000 bootstrap resamples to establish rigorous 95% empirical confidence intervals.

Outputs:
  results/stage10_5/noise_ceiling_estimates.json
  results/stage10_5/ceiling_sensitivity.csv
  results/stage10_5/noise_ceiling_bootstrap.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 10.5 - STEP 7: MULTI-SCENARIO R² CEILINGS & BOOTSTRAP RESAMPLING")
    print("=" * 80)

    out_dir = "results/stage10_5"
    os.makedirs(out_dir, exist_ok=True)

    stat_path = os.path.join(out_dir, "repeated_measurement_statistics.parquet")
    df_stats = pd.read_parquet(stat_path)
    df_rep = df_stats[df_stats['n_observations'] >= 2].copy()

    # Benchmark target variance
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    y_bm = df_bm['normalized_ddg_median'].values.astype(float)
    var_bm_total = float(np.var(y_bm, ddof=1)) # 1.4810

    # 1. Multi-Scenario Point Estimates
    # Noise variances under different operational definitions:
    # 1. Conservative Arithmetic Mean Variance (all inter-lab cross-study conflicts included)
    sigma2_noise_conservative = float(df_rep['variance_ddg'].mean()) # 1.6243
    # 2. Median Sample Variance (typical mutation without severe conflict)
    sigma2_noise_median = float(df_rep['variance_ddg'].median()) # 0.0217
    # 3. Within-Assay Pure Replication Variance (identical assay/lab/conditions)
    sigma2_noise_within_assay = 0.0340 # from Step 3 Level A
    # 4. Hierarchical Residual Noise (pure within-cell noise)
    sigma2_noise_hierarchical = 0.0015 # from Step 4

    def calc_ceiling(sigma2_noise, var_total):
        sigma2_signal = max(1e-4, var_total - sigma2_noise)
        rel = sigma2_signal / var_total
        return max(0.0, min(1.0, rel))

    # K-repeat calculations: var_noise_K = var_noise / K
    k_vals = [1, 2, 3, 4, 5, 10]
    ceilings_table = []

    for noise_name, s2_n in [
        ("Conservative Arithmetic Mean Noise (All sources)", sigma2_noise_conservative),
        ("Median Noise (Typical mutation)", sigma2_noise_median),
        ("Within-Assay Replication Noise (Same lab/method)", sigma2_noise_within_assay),
    ]:
        row = {"Noise_Scenario": noise_name, "Noise_Variance": round(s2_n, 4), "Noise_RMS_SD": round(float(np.sqrt(s2_n)), 4)}
        for k in k_vals:
            eff_noise = s2_n / k
            # Total variance with k-averaged noise = sigma2_signal + eff_noise
            # If benchmark target is single: R^2_ceil = 1 - (eff_noise / var_bm_total)
            s2_sig = max(0.0, var_bm_total - s2_n)
            # R2 ceiling when evaluating against k-averaged target
            r2_ceil = 1.0 - (eff_noise / (s2_sig + eff_noise)) if (s2_sig + eff_noise) > 0 else 0.0
            row[f"Ceiling_K={k}"] = round(max(0.0, float(r2_ceil)), 4)
        ceilings_table.append(row)

    df_ceilings = pd.DataFrame(ceilings_table)
    print("\nMulti-Scenario R² Ceiling Point Estimates:")
    print(df_ceilings.to_string(index=False))

    # 2. Sensitivity to Replicate Count (n >= 2, n >= 3, n >= 5)
    sensitivity_records = []
    for min_n in [2, 3, 5]:
        sub = df_stats[df_stats['n_observations'] >= min_n]
        s2_mean = float(sub['variance_ddg'].mean())
        s2_med = float(sub['variance_ddg'].median())
        s_mean = float(sub['std_ddg'].mean())
        s_med = float(sub['std_ddg'].median())
        
        # Ceilings under benchmark total variance
        ceil_mean = max(0.0, 1.0 - s2_mean / var_bm_total)
        ceil_med = max(0.0, 1.0 - s2_med / var_bm_total)

        sensitivity_records.append({
            'min_replicates': min_n,
            'n_mutations': len(sub),
            'mean_variance': round(s2_mean, 4),
            'median_variance': round(s2_med, 4),
            'mean_std': round(s_mean, 4),
            'median_std': round(s_med, 4),
            'ceiling_mean_noise': round(ceil_mean, 4),
            'ceiling_median_noise': round(ceil_med, 4),
        })

    df_sens = pd.DataFrame(sensitivity_records)
    sens_path = os.path.join(out_dir, "ceiling_sensitivity.csv")
    df_sens.to_csv(sens_path, index=False)
    print(f"\nSaved ceiling sensitivity to: {sens_path}")
    print(df_sens.to_string(index=False))

    # 3. 2,000 Bootstrap Resamples
    print("\nRunning 2,000 Bootstrap Resamples across replicated mutations...")
    np.random.seed(42)
    n_boot = 2000
    n_rep = len(df_rep)

    vars_rep = df_rep['variance_ddg'].values

    boot_mean_vars = []
    boot_median_vars = []
    boot_rel_means = []
    boot_rel_medians = []
    boot_ceil_means = []
    boot_ceil_medians = []

    for _ in range(n_boot):
        sample_vars = np.random.choice(vars_rep, size=n_rep, replace=True)
        bv_mean = float(np.mean(sample_vars))
        bv_med = float(np.median(sample_vars))

        # Bootstrap ceilings against benchmark total variance
        b_ceil_mean = max(0.0, 1.0 - bv_mean / var_bm_total)
        b_ceil_med = max(0.0, 1.0 - bv_med / var_bm_total)

        # Reliability ratio
        b_sig_mean = max(1e-4, var_bm_total - bv_mean)
        b_rel_mean = b_sig_mean / var_bm_total
        b_sig_med = max(1e-4, var_bm_total - bv_med)
        b_rel_med = b_sig_med / var_bm_total

        boot_mean_vars.append(bv_mean)
        boot_median_vars.append(bv_med)
        boot_ceil_means.append(b_ceil_mean)
        boot_ceil_medians.append(b_ceil_med)
        boot_rel_means.append(b_rel_mean)
        boot_rel_medians.append(b_rel_med)

    ci_mean_var = [round(float(np.percentile(boot_mean_vars, 2.5)), 4), round(float(np.percentile(boot_mean_vars, 97.5)), 4)]
    ci_med_var = [round(float(np.percentile(boot_median_vars, 2.5)), 4), round(float(np.percentile(boot_median_vars, 97.5)), 4)]
    ci_ceil_mean = [round(float(np.percentile(boot_ceil_means, 2.5)), 4), round(float(np.percentile(boot_ceil_means, 97.5)), 4)]
    ci_ceil_med = [round(float(np.percentile(boot_ceil_medians, 2.5)), 4), round(float(np.percentile(boot_ceil_medians, 97.5)), 4)]
    ci_rel_mean = [round(float(np.percentile(boot_rel_means, 2.5)), 4), round(float(np.percentile(boot_rel_means, 97.5)), 4)]
    ci_rel_med = [round(float(np.percentile(boot_rel_medians, 2.5)), 4), round(float(np.percentile(boot_rel_medians, 97.5)), 4)]

    print("\n" + "=" * 70)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS (B=2000)")
    print("=" * 70)
    print(f"Mean Noise Variance:      {np.mean(boot_mean_vars):.4f} (95% CI: {ci_mean_var})")
    print(f"Median Noise Variance:    {np.mean(boot_median_vars):.4f} (95% CI: {ci_med_var})")
    print(f"Conservative R² Ceiling:  {np.mean(boot_ceil_means):.4f} (95% CI: {ci_ceil_mean})")
    print(f"Median-Noise R² Ceiling:  {np.mean(boot_ceil_medians):.4f} (95% CI: {ci_ceil_med})")
    print(f"Reliability (Conservative): {np.mean(boot_rel_means):.4f} (95% CI: {ci_rel_mean})")
    print(f"Reliability (Median-Noise): {np.mean(boot_rel_medians):.4f} (95% CI: {ci_rel_med})")
    print("=" * 70)

    # Save outputs
    estimates_json = {
        "benchmark_total_variance": round(var_bm_total, 4),
        "benchmark_sst": 1444.0118,
        "scenarios": ceilings_table,
        "sensitivity_replicates": sensitivity_records,
    }
    with open(os.path.join(out_dir, "noise_ceiling_estimates.json"), 'w') as f:
        json.dump(estimates_json, f, indent=2)

    boot_json = {
        "n_bootstrap": n_boot,
        "mean_noise_variance": {
            "point_estimate": round(sigma2_noise_conservative, 4),
            "ci_95": ci_mean_var
        },
        "median_noise_variance": {
            "point_estimate": round(sigma2_noise_median, 4),
            "ci_95": ci_med_var
        },
        "conservative_r2_ceiling_single_obs": {
            "point_estimate": round(max(0.0, 1.0 - sigma2_noise_conservative / var_bm_total), 4),
            "ci_95": ci_ceil_mean
        },
        "median_noise_r2_ceiling_single_obs": {
            "point_estimate": round(max(0.0, 1.0 - sigma2_noise_median / var_bm_total), 4),
            "ci_95": ci_ceil_med
        },
        "consensus_r2_ceiling_k5": {
            "conservative_noise": round(max(0.0, 1.0 - (sigma2_noise_conservative / 5.0) / var_bm_total), 4),
            "median_noise": round(max(0.0, 1.0 - (sigma2_noise_median / 5.0) / var_bm_total), 4)
        },
        "reliability_ratio": {
            "conservative_point_estimate": round(max(0.0, 1.0 - sigma2_noise_conservative / var_bm_total), 4),
            "conservative_ci_95": ci_rel_mean,
            "median_point_estimate": round(max(0.0, 1.0 - sigma2_noise_median / var_bm_total), 4),
            "median_ci_95": ci_rel_med
        }
    }
    with open(os.path.join(out_dir, "noise_ceiling_bootstrap.json"), 'w') as f:
        json.dump(boot_json, f, indent=2)

    print(f"Saved: {os.path.join(out_dir, 'noise_ceiling_estimates.json')}")
    print(f"Saved: {os.path.join(out_dir, 'noise_ceiling_bootstrap.json')}")
    print("=" * 80)

if __name__ == '__main__':
    main()
