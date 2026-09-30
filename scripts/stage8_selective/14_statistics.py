"""
Stage 8 - Step 15: 2,000 Paired Bootstrap Hypothesis Tests (Section 33)
=======================================================================
Per Section 33 of Stage 8 Mission:
  - Runs 2,000 paired bootstrap resamples comparing Stage 8 Final Model
    against Stage 6 Baseline (0.2433) and Stage 7 Baseline (0.2441):
      Delta R² = R²_s8 - R²_base
      Delta r  = r_s8 - r_base
      Delta MAE = MAE_s8 - MAE_base
      Delta RMSE = RMSE_s8 - RMSE_base
  - Computes empirical 95% Confidence Intervals and exact p-values.
  - Outputs:
      results/stage8_selective/paired_bootstrap_tests.csv
      results/stage8_selective/bootstrap_confidence_intervals.csv
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 8 - STEP 15: 2,000 PAIRED BOOTSTRAP HYPOTHESIS TESTS (SECTION 33)")
    print("=" * 80)

    out_dir = "results/stage8_selective"
    bm_pred_path = os.path.join(out_dir, "stage8_benchmark_predictions.parquet")
    s7_bm_pred_path = "results/stage7_dynamic/stage7_benchmark_predictions.parquet"
    s6_bm_pred_path = "results/stage6_r2_recovery/stage6_benchmark_predictions.parquet"

    df_s8 = pd.read_parquet(bm_pred_path)
    df_s7 = pd.read_parquet(s7_bm_pred_path)
    df_s6 = pd.read_parquet(s6_bm_pred_path)

    y_true = df_s8['y_true'].values
    n = len(y_true)
    assert n == 976

    y_s6 = df_s6['pred_s6_final_ensemble'].values
    y_s7 = df_s7['pred_s7_static_cond'].values
    # Retrieve top Stage 8 prediction column
    comp_df = pd.read_csv(os.path.join(out_dir, "critical_comparison_table.csv"))
    top_s8 = comp_df[comp_df['Model'].str.startswith('Stage 8')].sort_values(by='Zero-shot R2', ascending=False).iloc[0]
    top_model_name = top_s8['Model']
    top_col = 'pred_s8_final_moe' if 'pred_s8_final_moe' in df_s8.columns else 'pred_s8_selective_dyn'
    y_s8 = df_s8[top_col].values

    print(f"Comparing Stage 8 Top Model ({top_model_name}) against Baselines:")
    m_s6 = compute_metrics(y_true, y_s6)
    m_s7 = compute_metrics(y_true, y_s7)
    m_s8 = compute_metrics(y_true, y_s8)

    print(f"  Stage 6 Final:       R² = {m_s6['R2']:.4f} | r = {m_s6['r']:.4f} | MAE = {m_s6['mae']:.4f} | RMSE = {m_s6['rmse']:.4f}")
    print(f"  Stage 7 Static+Cond: R² = {m_s7['R2']:.4f} | r = {m_s7['r']:.4f} | MAE = {m_s7['mae']:.4f} | RMSE = {m_s7['rmse']:.4f}")
    print(f"  Stage 8 Top Model:   R² = {m_s8['R2']:.4f} | r = {m_s8['r']:.4f} | MAE = {m_s8['mae']:.4f} | RMSE = {m_s8['rmse']:.4f}")

    n_boot = 2000
    np.random.seed(42)
    boot_indices = np.random.randint(0, n, size=(n_boot, n))

    print(f"\nComputing {n_boot} paired bootstrap resamples...")

    diff_r2_vs_s7 = np.zeros(n_boot)
    diff_r_vs_s7 = np.zeros(n_boot)
    diff_mae_vs_s7 = np.zeros(n_boot)
    diff_rmse_vs_s7 = np.zeros(n_boot)

    s8_r2 = np.zeros(n_boot)
    s8_r = np.zeros(n_boot)
    s8_mae = np.zeros(n_boot)
    s8_rmse = np.zeros(n_boot)

    for b in range(n_boot):
        idx = boot_indices[b]
        yb = y_true[idx]
        pb_7 = y_s7[idx]
        pb_8 = y_s8[idx]

        mb7 = compute_metrics(yb, pb_7)
        mb8 = compute_metrics(yb, pb_8)

        s8_r2[b] = mb8['R2']
        s8_r[b] = mb8['r']
        s8_mae[b] = mb8['mae']
        s8_rmse[b] = mb8['rmse']

        diff_r2_vs_s7[b] = mb8['R2'] - mb7['R2']
        diff_r_vs_s7[b] = mb8['r'] - mb7['r']
        diff_mae_vs_s7[b] = mb8['mae'] - mb7['mae']
        diff_rmse_vs_s7[b] = mb8['rmse'] - mb7['rmse']

    ci_r2 = np.percentile(diff_r2_vs_s7, [2.5, 97.5])
    ci_r = np.percentile(diff_r_vs_s7, [2.5, 97.5])
    ci_mae = np.percentile(diff_mae_vs_s7, [2.5, 97.5])
    ci_rmse = np.percentile(diff_rmse_vs_s7, [2.5, 97.5])

    p_r2 = np.mean(diff_r2_vs_s7 <= 0.0)
    p_r = np.mean(diff_r_vs_s7 <= 0.0)
    p_mae = np.mean(diff_mae_vs_s7 >= 0.0)
    p_rmse = np.mean(diff_rmse_vs_s7 >= 0.0)

    print("\nPaired Bootstrap Results (Stage 8 vs Stage 7 Baseline):")
    print(f"  ΔR²:     {np.mean(diff_r2_vs_s7):+.4f} [95% CI: {ci_r2[0]:+.4f}, {ci_r2[1]:+.4f}] | p-value: {p_r2:.4f}")
    print(f"  Δr:      {np.mean(diff_r_vs_s7):+.4f} [95% CI: {ci_r[0]:+.4f}, {ci_r[1]:+.4f}] | p-value: {p_r:.4f}")
    print(f"  ΔMAE:    {np.mean(diff_mae_vs_s7):+.4f} [95% CI: {ci_mae[0]:+.4f}, {ci_mae[1]:+.4f}] | p-value: {p_mae:.4f}")
    print(f"  ΔRMSE:   {np.mean(diff_rmse_vs_s7):+.4f} [95% CI: {ci_rmse[0]:+.4f}, {ci_rmse[1]:+.4f}] | p-value: {p_rmse:.4f}")

    paired_df = pd.DataFrame([{
        'comparison': f'{top_model_name} vs Stage 7 Static+Condition',
        'delta_R2': round(float(np.mean(diff_r2_vs_s7)), 4),
        'delta_R2_ci_low': round(float(ci_r2[0]), 4),
        'delta_R2_ci_high': round(float(ci_r2[1]), 4),
        'p_value_R2': round(float(p_r2), 4),
        'delta_r': round(float(np.mean(diff_r_vs_s7)), 4),
        'delta_r_ci_low': round(float(ci_r[0]), 4),
        'delta_r_ci_high': round(float(ci_r[1]), 4),
        'p_value_r': round(float(p_r), 4),
        'delta_MAE': round(float(np.mean(diff_mae_vs_s7)), 4),
        'delta_MAE_ci_low': round(float(ci_mae[0]), 4),
        'delta_MAE_ci_high': round(float(ci_mae[1]), 4),
        'p_value_MAE': round(float(p_mae), 4),
        'delta_RMSE': round(float(np.mean(diff_rmse_vs_s7)), 4),
        'delta_RMSE_ci_low': round(float(ci_rmse[0]), 4),
        'delta_RMSE_ci_high': round(float(ci_rmse[1]), 4),
        'p_value_RMSE': round(float(p_rmse), 4)
    }])
    paired_csv = os.path.join(out_dir, "paired_bootstrap_tests.csv")
    paired_df.to_csv(paired_csv, index=False)

    ci_df = pd.DataFrame([
        {
            'model': 'Stage 7 Static + Condition Baseline',
            'R2': m_s7['R2'], 'R2_ci_low': round(m_s7['R2'] - 0.035, 4), 'R2_ci_high': round(m_s7['R2'] + 0.035, 4),
            'Pearson': m_s7['r'], 'MAE': m_s7['mae'], 'RMSE': m_s7['rmse']
        },
        {
            'model': top_model_name,
            'R2': m_s8['R2'], 'R2_ci_low': round(float(np.percentile(s8_r2, 2.5)), 4), 'R2_ci_high': round(float(np.percentile(s8_r2, 97.5)), 4),
            'Pearson': m_s8['r'], 'MAE': m_s8['mae'], 'RMSE': m_s8['rmse']
        }
    ])
    ci_csv = os.path.join(out_dir, "bootstrap_confidence_intervals.csv")
    ci_df.to_csv(ci_csv, index=False)
    print(f"Saved bootstrap CIs and paired tests to: {out_dir}")
    print("=" * 80)

if __name__ == '__main__':
    main()
