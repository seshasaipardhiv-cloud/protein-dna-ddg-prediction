"""
Stage 9 - Step 15: 2,000 Paired Bootstrap Hypothesis Tests (Section 33)
=======================================================================
Per Section 33 of Stage 9 Mission:
  - Runs 2,000 paired bootstrap resamples comparing Stage 9 against
    Stage 7 Baseline (0.2441) and Stage 8 Baseline (0.2448):
      Delta R²   = R²_s9 - R²_base
      Delta r    = r_s9 - r_base
      Delta MAE  = MAE_s9 - MAE_base
      Delta RMSE = RMSE_s9 - RMSE_base
  - Computes empirical 95% Confidence Intervals and exact p-values for:
      H0: Delta R² <= 0
  - Outputs:
      results/stage9_latent_ddg/paired_bootstrap_tests.csv
      results/stage9_latent_ddg/bootstrap_confidence_intervals.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 9 - STEP 15: 2,000 PAIRED BOOTSTRAP HYPOTHESIS TESTS (SECTION 33)")
    print("=" * 80)

    out_dir = "results/stage9_latent_ddg"
    bm_pred_path = os.path.join(out_dir, "stage9_benchmark_predictions.parquet")
    s8_bm_pred_path = "results/stage8_selective/stage8_benchmark_predictions.parquet"
    s7_bm_pred_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"

    assert os.path.exists(bm_pred_path), f"Missing {bm_pred_path}"
    assert os.path.exists(s8_bm_pred_path), f"Missing {s8_bm_pred_path}"
    assert os.path.exists(s7_bm_pred_path), f"Missing {s7_bm_pred_path}"

    df_s9 = pd.read_parquet(bm_pred_path)
    df_s8 = pd.read_parquet(s8_bm_pred_path)
    df_s7 = pd.read_parquet(s7_bm_pred_path)

    y_true = df_s9['y_true'].values
    n = len(y_true)
    assert n == 976

    y_s7 = df_s7['pred_s7_static_cond'].values
    y_s8 = df_s8['pred_s8_final_moe'].values
    y_s9 = df_s9['pred_s9_final_moe'].values if 'pred_s9_final_moe' in df_s9.columns else df_s9['pred_s9_atomic_hbond'].values

    m_s7 = compute_metrics(y_true, y_s7)
    m_s8 = compute_metrics(y_true, y_s8)
    m_s9 = compute_metrics(y_true, y_s9)

    print(f"Comparing Stage 9 Final Model against Baselines:")
    print(f"  Stage 7 Static+Cond:      R² = {m_s7['R2']:.4f} | r = {m_s7['r']:.4f} | MAE = {m_s7['mae']:.4f} | RMSE = {m_s7['rmse']:.4f}")
    print(f"  Stage 8 Full Selective:   R² = {m_s8['R2']:.4f} | r = {m_s8['r']:.4f} | MAE = {m_s8['mae']:.4f} | RMSE = {m_s8['rmse']:.4f}")
    print(f"  Stage 9 Final Model:      R² = {m_s9['R2']:.4f} | r = {m_s9['r']:.4f} | MAE = {m_s9['mae']:.4f} | RMSE = {m_s9['rmse']:.4f}")

    n_boot = 2000
    np.random.seed(42)
    boot_indices = np.random.randint(0, n, size=(n_boot, n))

    print(f"\nComputing {n_boot} paired bootstrap resamples...")

    diff_r2_vs_s8 = np.zeros(n_boot)
    diff_r_vs_s8 = np.zeros(n_boot)
    diff_mae_vs_s8 = np.zeros(n_boot)
    diff_rmse_vs_s8 = np.zeros(n_boot)

    s9_r2 = np.zeros(n_boot)
    s9_r = np.zeros(n_boot)
    s9_mae = np.zeros(n_boot)
    s9_rmse = np.zeros(n_boot)

    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_true[idx]
        pb_8 = y_s8[idx]
        pb_9 = y_s9[idx]

        mb8 = compute_metrics(yb, pb_8)
        mb9 = compute_metrics(yb, pb_9)

        s9_r2[b] = mb9['R2']
        s9_r[b] = mb9['r']
        s9_mae[b] = mb9['mae']
        s9_rmse[b] = mb9['rmse']

        diff_r2_vs_s8[b] = mb9['R2'] - mb8['R2']
        diff_r_vs_s8[b] = mb9['r'] - mb8['r']
        diff_mae_vs_s8[b] = mb9['mae'] - mb8['mae']
        diff_rmse_vs_s8[b] = mb9['rmse'] - mb8['rmse']

    # 95% Confidence Intervals for Stage 9
    ci_s9_r2 = np.percentile(s9_r2, [2.5, 97.5])
    ci_s9_r = np.percentile(s9_r, [2.5, 97.5])
    ci_s9_mae = np.percentile(s9_mae, [2.5, 97.5])
    ci_s9_rmse = np.percentile(s9_rmse, [2.5, 97.5])

    # 95% CI for Differences vs Stage 8
    ci_diff_r2 = np.percentile(diff_r2_vs_s8, [2.5, 97.5])
    ci_diff_r = np.percentile(diff_r_vs_s8, [2.5, 97.5])
    ci_diff_mae = np.percentile(diff_mae_vs_s8, [2.5, 97.5])
    ci_diff_rmse = np.percentile(diff_rmse_vs_s8, [2.5, 97.5])

    p_val_r2 = float(np.mean(diff_r2_vs_s8 <= 0.0))
    p_val_r = float(np.mean(diff_r_vs_s8 <= 0.0))

    print(f"\nEmpirical 95% Bootstrap Confidence Intervals (Stage 9):")
    print(f"  R²:        [{ci_s9_r2[0]:.4f}, {ci_s9_r2[1]:.4f}] (mean={np.mean(s9_r2):.4f})")
    print(f"  Pearson r: [{ci_s9_r[0]:.4f}, {ci_s9_r[1]:.4f}] (mean={np.mean(s9_r):.4f})")
    print(f"  MAE:       [{ci_s9_mae[0]:.4f}, {ci_s9_mae[1]:.4f}] (mean={np.mean(s9_mae):.4f})")
    print(f"  RMSE:      [{ci_s9_rmse[0]:.4f}, {ci_s9_rmse[1]:.4f}] (mean={np.mean(s9_rmse):.4f})")

    print(f"\nPaired Differences vs Stage 8 Baseline:")
    print(f"  ΔR²:   {np.mean(diff_r2_vs_s8):+.4f} (95% CI: [{ci_diff_r2[0]:+.4f}, {ci_diff_r2[1]:+.4f}]) | p-value = {p_val_r2:.4f}")
    print(f"  Δr:    {np.mean(diff_r_vs_s8):+.4f} (95% CI: [{ci_diff_r[0]:+.4f}, {ci_diff_r[1]:+.4f}]) | p-value = {p_val_r:.4f}")
    print(f"  ΔMAE:  {np.mean(diff_mae_vs_s8):+.4f} (95% CI: [{ci_diff_mae[0]:+.4f}, {ci_diff_mae[1]:+.4f}])")
    print(f"  ΔRMSE: {np.mean(diff_rmse_vs_s8):+.4f} (95% CI: [{ci_diff_rmse[0]:+.4f}, {ci_diff_rmse[1]:+.4f}])")

    # Save summary tables
    df_ci = pd.DataFrame([
        {'metric': 'R2', 'mean': np.mean(s9_r2), 'ci_2.5': ci_s9_r2[0], 'ci_97.5': ci_s9_r2[1]},
        {'metric': 'Pearson_r', 'mean': np.mean(s9_r), 'ci_2.5': ci_s9_r[0], 'ci_97.5': ci_s9_r[1]},
        {'metric': 'MAE', 'mean': np.mean(s9_mae), 'ci_2.5': ci_s9_mae[0], 'ci_97.5': ci_s9_mae[1]},
        {'metric': 'RMSE', 'mean': np.mean(s9_rmse), 'ci_2.5': ci_s9_rmse[0], 'ci_97.5': ci_s9_rmse[1]},
    ])
    df_ci.to_csv(os.path.join(out_dir, "bootstrap_confidence_intervals.csv"), index=False)

    df_paired = pd.DataFrame([
        {'comparison': 'Stage 9 vs Stage 8', 'delta_R2_mean': np.mean(diff_r2_vs_s8),
         'delta_R2_ci_lower': ci_diff_r2[0], 'delta_R2_ci_upper': ci_diff_r2[1], 'p_value_R2': p_val_r2,
         'delta_r_mean': np.mean(diff_r_vs_s8), 'delta_r_ci_lower': ci_diff_r[0], 'delta_r_ci_upper': ci_diff_r[1], 'p_value_r': p_val_r,
         'delta_mae_mean': np.mean(diff_mae_vs_s8), 'delta_rmse_mean': np.mean(diff_rmse_vs_s8)}
    ])
    df_paired.to_csv(os.path.join(out_dir, "paired_bootstrap_tests.csv"), index=False)

    print(f"\nSaved bootstrap test artifacts to {out_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
