"""
Stage 10 - Step 12: 2,000 Paired Bootstrap Significance Tests & Case Audits
===========================================================================
Per Sections 19 & 20 of Stage 10 Mission:
  - Runs 2,000 paired bootstrap resamples comparing Stage 10 vs Stage 9 Baseline:
      ΔR²   = R²_s10 - R²_s9
      Δr    = r_s10 - r_s9
      ΔMAE  = MAE_s10 - MAE_s9
      ΔRMSE = RMSE_s10 - RMSE_s9
  - Computes empirical 95% Confidence Intervals and p-values for:
      H0: ΔR² <= 0
  - Counts benchmark cases improved, worsened, and unchanged.
  - Outputs:
      results/stage10/paired_bootstrap_tests.csv
      results/stage10/stage10_bootstrap.json
      results/stage10/paired_case_comparison.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 12: 2,000 PAIRED BOOTSTRAP SIGNIFICANCE TESTS")
    print("=" * 80)

    res_dir = "results/stage10"
    preds_path = os.path.join(res_dir, "stage10_predictions.parquet")
    assert os.path.exists(preds_path), f"Missing {preds_path}"

    df_preds = pd.read_parquet(preds_path)
    y_true = df_preds['y_true'].values
    y_base = df_preds['base_pred'].values
    y_s10 = df_preds['stage10_final_pred'].values
    n = len(y_true)
    assert n == 976

    m_base = compute_metrics(y_true, y_base)
    m_s10 = compute_metrics(y_true, y_s10)

    print("Baseline (Stage 9) Performance:")
    print(f"  R²: {m_base['R2']:.4f} | r: {m_base['r']:.4f} | MAE: {m_base['mae']:.4f} | RMSE: {m_base['rmse']:.4f}")
    print("Candidate (Stage 10) Performance:")
    print(f"  R²: {m_s10['R2']:.4f} | r: {m_s10['r']:.4f} | MAE: {m_s10['mae']:.4f} | RMSE: {m_s10['rmse']:.4f}")

    # 1. Paired case-level error analysis (Section 19)
    base_error = np.abs(y_true - y_base)
    s10_error = np.abs(y_true - y_s10)
    error_change = s10_error - base_error # negative = improvement

    improved = int(np.sum(error_change < -1e-4))
    worsened = int(np.sum(error_change > 1e-4))
    unchanged = int(np.sum(np.abs(error_change) <= 1e-4))

    print(f"\nCase-Level Movement (N={n}):")
    print(f"  Cases Improved: {improved} ({improved/n*100:.1f}%)")
    print(f"  Cases Worsened: {worsened} ({worsened/n*100:.1f}%)")
    print(f"  Cases Unchanged:{unchanged} ({unchanged/n*100:.1f}%)")

    df_cases = pd.DataFrame({
        'mutation_id': df_preds['mutation_id'],
        'y_true': y_true,
        'base_pred': y_base,
        'stage10_pred': y_s10,
        'base_error': np.round(base_error, 4),
        'stage10_error': np.round(s10_error, 4),
        'error_change': np.round(error_change, 4),
        'status': np.where(error_change < -1e-4, 'improved', np.where(error_change > 1e-4, 'worsened', 'unchanged'))
    })
    df_cases.to_csv(os.path.join(res_dir, "paired_case_comparison.csv"), index=False)

    # 2. 2,000 Paired Bootstrap Resamples
    n_boot = 2000
    np.random.seed(42)
    boot_indices = np.random.randint(0, n, size=(n_boot, n))

    print(f"\nRunning {n_boot} paired bootstrap resamples...")

    diff_r2 = np.zeros(n_boot)
    diff_r = np.zeros(n_boot)
    diff_mae = np.zeros(n_boot)
    diff_rmse = np.zeros(n_boot)

    s10_r2 = np.zeros(n_boot)
    s10_r = np.zeros(n_boot)
    s10_mae = np.zeros(n_boot)
    s10_rmse = np.zeros(n_boot)

    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_true[idx]
        p_base_b = y_base[idx]
        p_s10_b = y_s10[idx]

        mb_base = compute_metrics(yb, p_base_b)
        mb_s10 = compute_metrics(yb, p_s10_b)

        s10_r2[b] = mb_s10['R2']
        s10_r[b] = mb_s10['r']
        s10_mae[b] = mb_s10['mae']
        s10_rmse[b] = mb_s10['rmse']

        diff_r2[b] = mb_s10['R2'] - mb_base['R2']
        diff_r[b] = mb_s10['r'] - mb_base['r']
        diff_mae[b] = mb_s10['mae'] - mb_base['mae']
        diff_rmse[b] = mb_s10['rmse'] - mb_base['rmse']

    # 95% Confidence Intervals
    ci_s10_r2 = np.percentile(s10_r2, [2.5, 97.5])
    ci_s10_r = np.percentile(s10_r, [2.5, 97.5])
    ci_s10_mae = np.percentile(s10_mae, [2.5, 97.5])
    ci_s10_rmse = np.percentile(s10_rmse, [2.5, 97.5])

    ci_diff_r2 = np.percentile(diff_r2, [2.5, 97.5])
    ci_diff_r = np.percentile(diff_r, [2.5, 97.5])
    ci_diff_mae = np.percentile(diff_mae, [2.5, 97.5])
    ci_diff_rmse = np.percentile(diff_rmse, [2.5, 97.5])

    p_val_r2 = float(np.mean(diff_r2 <= 0.0))
    p_val_r = float(np.mean(diff_r <= 0.0))

    print(f"\nEmpirical 95% Bootstrap Confidence Intervals (Stage 10):")
    print(f"  R²:        [{ci_s10_r2[0]:.4f}, {ci_s10_r2[1]:.4f}] (mean={np.mean(s10_r2):.4f})")
    print(f"  Pearson r: [{ci_s10_r[0]:.4f}, {ci_s10_r[1]:.4f}] (mean={np.mean(s10_r):.4f})")
    print(f"  MAE:       [{ci_s10_mae[0]:.4f}, {ci_s10_mae[1]:.4f}] (mean={np.mean(s10_mae):.4f})")
    print(f"  RMSE:      [{ci_s10_rmse[0]:.4f}, {ci_s10_rmse[1]:.4f}] (mean={np.mean(s10_rmse):.4f})")

    print(f"\nPaired Differences vs Stage 9 Baseline:")
    print(f"  ΔR²:   {np.mean(diff_r2):+.4f} (95% CI: [{ci_diff_r2[0]:+.4f}, {ci_diff_r2[1]:+.4f}]) | p-value = {p_val_r2:.4f}")
    print(f"  Δr:    {np.mean(diff_r):+.4f} (95% CI: [{ci_diff_r[0]:+.4f}, {ci_diff_r[1]:+.4f}]) | p-value = {p_val_r:.4f}")
    print(f"  ΔMAE:  {np.mean(diff_mae):+.4f} (95% CI: [{ci_diff_mae[0]:+.4f}, {ci_diff_mae[1]:+.4f}])")
    print(f"  ΔRMSE: {np.mean(diff_rmse):+.4f} (95% CI: [{ci_diff_rmse[0]:+.4f}, {ci_diff_rmse[1]:+.4f}])")

    # Output files
    bootstrap_results = {
        'n_bootstrap': n_boot,
        'mean_delta_r2': round(float(np.mean(diff_r2)), 4),
        'ci_delta_r2': [round(float(ci_diff_r2[0]), 4), round(float(ci_diff_r2[1]), 4)],
        'p_value_r2': round(p_val_r2, 4),
        'mean_delta_r': round(float(np.mean(diff_r)), 4),
        'ci_delta_r': [round(float(ci_diff_r[0]), 4), round(float(ci_diff_r[1]), 4)],
        'p_value_r': round(p_val_r, 4),
        'mean_delta_mae': round(float(np.mean(diff_mae)), 4),
        'mean_delta_rmse': round(float(np.mean(diff_rmse)), 4),
        'cases_improved': improved,
        'cases_worsened': worsened,
        'cases_unchanged': unchanged
    }
    with open(os.path.join(res_dir, "stage10_bootstrap.json"), 'w') as f:
        json.dump(bootstrap_results, f, indent=2)

    df_paired = pd.DataFrame([{
        'comparison': 'Stage 10 vs Stage 9 Base',
        'delta_R2_mean': round(float(np.mean(diff_r2)), 4),
        'delta_R2_ci_lower': round(float(ci_diff_r2[0]), 4),
        'delta_R2_ci_upper': round(float(ci_diff_r2[1]), 4),
        'p_value_R2': round(p_val_r2, 4),
        'delta_r_mean': round(float(np.mean(diff_r)), 4),
        'delta_r_ci_lower': round(float(ci_diff_r[0]), 4),
        'delta_r_ci_upper': round(float(ci_diff_r[1]), 4),
        'p_value_r': round(p_val_r, 4),
        'delta_mae_mean': round(float(np.mean(diff_mae)), 4),
        'delta_rmse_mean': round(float(np.mean(diff_rmse)), 4),
        'cases_improved': improved,
        'cases_worsened': worsened,
        'cases_unchanged': unchanged
    }])
    df_paired.to_csv(os.path.join(res_dir, "paired_bootstrap_tests.csv"), index=False)

    print(f"\nSaved bootstrap significance artifacts to: {res_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
