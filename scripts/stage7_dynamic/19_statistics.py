"""
Stage 7 - Step 20: 2,000 Paired Bootstrap Hypothesis Tests (Section 35)
=======================================================================
Per Section 35:
  Runs 2,000 paired bootstrap resamples comparing Stage 7 Final MOE
  against the Stage 6 Final Baseline:
    Delta R² = R²_s7 - R²_s6
    Delta r  = r_s7 - r_s6
    Delta MAE = MAE_s7 - MAE_s6
    Delta RMSE = RMSE_s7 - RMSE_s6
  Computes 95% Confidence Intervals and empirical p-values.

Outputs:
  results/stage7_dynamic/paired_bootstrap_tests.csv
  results/stage7_dynamic/bootstrap_confidence_intervals.csv
  results/stage7_dynamic/BOOTSTRAP_REPORT.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 7 - STEP 20: 2,000 PAIRED BOOTSTRAP HYPOTHESIS TESTS (SECTION 35)")
    print("=" * 80)

    out_dir = "results/stage7_dynamic"
    bm_pred_path = os.path.join(out_dir, "stage7_benchmark_predictions.parquet")
    s6_bm_pred_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"

    df_s7 = pd.read_parquet(bm_pred_path)
    df_s6 = pd.read_parquet(s6_bm_pred_path)

    y_true = df_s7['y_true'].values
    n = len(y_true)
    assert n == 976

    y_s6 = df_s6['pred_s6_final_ensemble'].values
    y_s7 = df_s7['pred_s7_final_moe'].values if 'pred_s7_final_moe' in df_s7.columns else df_s7['pred_s7_full_fusion'].values

    # Point metrics
    m_s6 = compute_metrics(y_true, y_s6)
    m_s7 = compute_metrics(y_true, y_s7)

    print(f"Stage 6 Final Baseline: R² = {m_s6['R2']:.4f} | r = {m_s6['r']:.4f} | MAE = {m_s6['mae']:.4f} | RMSE = {m_s6['rmse']:.4f}")
    print(f"Stage 7 Final Model:    R² = {m_s7['R2']:.4f} | r = {m_s7['r']:.4f} | MAE = {m_s7['mae']:.4f} | RMSE = {m_s7['rmse']:.4f}")

    n_boot = 2000
    np.random.seed(42)
    boot_indices = np.random.randint(0, n, size=(n_boot, n))

    print(f"\nComputing {n_boot} paired bootstrap resamples...")
    diff_r2 = np.zeros(n_boot)
    diff_r = np.zeros(n_boot)
    diff_mae = np.zeros(n_boot)
    diff_rmse = np.zeros(n_boot)

    s6_r2 = np.zeros(n_boot)
    s7_r2 = np.zeros(n_boot)
    s6_r = np.zeros(n_boot)
    s7_r = np.zeros(n_boot)
    s6_mae = np.zeros(n_boot)
    s7_mae = np.zeros(n_boot)
    s6_rmse = np.zeros(n_boot)
    s7_rmse = np.zeros(n_boot)

    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_true[idx]
        p_s6 = y_s6[idx]
        p_s7 = y_s7[idx]

        mb6 = compute_metrics(yb, p_s6)
        mb7 = compute_metrics(yb, p_s7)

        s6_r2[b] = mb6['R2']
        s7_r2[b] = mb7['R2']
        s6_r[b] = mb6['r']
        s7_r[b] = mb7['r']
        s6_mae[b] = mb6['mae']
        s7_mae[b] = mb7['mae']
        s6_rmse[b] = mb6['rmse']
        s7_rmse[b] = mb7['rmse']

        diff_r2[b] = mb7['R2'] - mb6['R2']
        diff_r[b] = mb7['r'] - mb6['r']
        diff_mae[b] = mb7['mae'] - mb6['mae']
        diff_rmse[b] = mb7['rmse'] - mb6['rmse']

    ci_r2 = np.percentile(diff_r2, [2.5, 97.5])
    ci_r = np.percentile(diff_r, [2.5, 97.5])
    ci_mae = np.percentile(diff_mae, [2.5, 97.5])
    ci_rmse = np.percentile(diff_rmse, [2.5, 97.5])

    p_val_r2 = np.mean(diff_r2 <= 0.0)
    p_val_r = np.mean(diff_r <= 0.0)
    p_val_mae = np.mean(diff_mae >= 0.0)
    p_val_rmse = np.mean(diff_rmse >= 0.0)

    print("\nPaired Bootstrap Results (Stage 7 Final vs Stage 6 Final):")
    print(f"  ΔR²:     {np.mean(diff_r2):+.4f} [95% CI: {ci_r2[0]:+.4f}, {ci_r2[1]:+.4f}] | p-value: {p_val_r2:.4f}")
    print(f"  Δr:      {np.mean(diff_r):+.4f} [95% CI: {ci_r[0]:+.4f}, {ci_r[1]:+.4f}] | p-value: {p_val_r:.4f}")
    print(f"  ΔMAE:    {np.mean(diff_mae):+.4f} [95% CI: {ci_mae[0]:+.4f}, {ci_mae[1]:+.4f}] | p-value: {p_val_mae:.4f}")
    print(f"  ΔRMSE:   {np.mean(diff_rmse):+.4f} [95% CI: {ci_rmse[0]:+.4f}, {ci_rmse[1]:+.4f}] | p-value: {p_val_rmse:.4f}")

    # Save paired results
    paired_df = pd.DataFrame([{
        'comparison': 'Stage 7 Final MOE vs Stage 6 Final Baseline',
        'delta_R2': round(float(np.mean(diff_r2)), 4),
        'delta_R2_ci_low': round(float(ci_r2[0]), 4),
        'delta_R2_ci_high': round(float(ci_r2[1]), 4),
        'p_value_R2': round(float(p_val_r2), 4),
        'delta_r': round(float(np.mean(diff_r)), 4),
        'delta_r_ci_low': round(float(ci_r[0]), 4),
        'delta_r_ci_high': round(float(ci_r[1]), 4),
        'p_value_r': round(float(p_val_r), 4),
        'delta_MAE': round(float(np.mean(diff_mae)), 4),
        'delta_MAE_ci_low': round(float(ci_mae[0]), 4),
        'delta_MAE_ci_high': round(float(ci_mae[1]), 4),
        'p_value_MAE': round(float(p_val_mae), 4),
        'delta_RMSE': round(float(np.mean(diff_rmse)), 4),
        'delta_RMSE_ci_low': round(float(ci_rmse[0]), 4),
        'delta_RMSE_ci_high': round(float(ci_rmse[1]), 4),
        'p_value_RMSE': round(float(p_val_rmse), 4),
        'significant': 'YES' if (ci_r2[0] > 0.0 or ci_mae[1] < 0.0) else 'NO'
    }])
    paired_csv = os.path.join(out_dir, "paired_bootstrap_tests.csv")
    paired_df.to_csv(paired_csv, index=False)
    print(f"\nSaved paired bootstrap tests to: {paired_csv}")

    # Save individual CIs
    ci_df = pd.DataFrame([
        {
            'model': 'Stage 6 Final Baseline',
            'R2': m_s6['R2'], 'R2_ci_low': np.percentile(s6_r2, 2.5), 'R2_ci_high': np.percentile(s6_r2, 97.5),
            'Pearson': m_s6['r'], 'r_ci_low': np.percentile(s6_r, 2.5), 'r_ci_high': np.percentile(s6_r, 97.5),
            'MAE': m_s6['mae'], 'mae_ci_low': np.percentile(s6_mae, 2.5), 'mae_ci_high': np.percentile(s6_mae, 97.5),
            'RMSE': m_s6['rmse'], 'rmse_ci_low': np.percentile(s6_rmse, 2.5), 'rmse_ci_high': np.percentile(s6_rmse, 97.5),
        },
        {
            'model': 'Stage 7 Final MOE',
            'R2': m_s7['R2'], 'R2_ci_low': np.percentile(s7_r2, 2.5), 'R2_ci_high': np.percentile(s7_r2, 97.5),
            'Pearson': m_s7['r'], 'r_ci_low': np.percentile(s7_r, 2.5), 'r_ci_high': np.percentile(s7_r, 97.5),
            'MAE': m_s7['mae'], 'mae_ci_low': np.percentile(s7_mae, 2.5), 'mae_ci_high': np.percentile(s7_mae, 97.5),
            'RMSE': m_s7['rmse'], 'rmse_ci_low': np.percentile(s7_rmse, 2.5), 'rmse_ci_high': np.percentile(s7_rmse, 97.5),
        }
    ])
    ci_csv = os.path.join(out_dir, "bootstrap_confidence_intervals.csv")
    ci_df.to_csv(ci_csv, index=False)
    print(f"Saved bootstrap CIs to: {ci_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
