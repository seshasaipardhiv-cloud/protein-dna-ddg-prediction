"""
Stage 6 - Step 15: Statistical Significance & 2,000 Bootstrap Confidence Intervals
================================================================================
Per Section 31:
  - 2,000 bootstrap resamples on the untouched 976 benchmark
  - 95% Confidence Intervals for R², Pearson r, MAE, RMSE
  - Paired bootstrap hypothesis tests for Stage 4 MOE baseline vs Stage 6 models:
      ΔR² = R²_s6 - R²_s4
      ΔMAE = MAE_s6 - MAE_s4
      ΔRMSE = RMSE_s6 - RMSE_s4
      ΔPearson = r_s6 - r_s4
  - Empirical p-values and significance markers

Outputs:
  results/stage6_r2_recovery/bootstrap_confidence_intervals.csv
  results/stage6_r2_recovery/paired_significance_tests.csv
  results/stage6_r2_recovery/BOOTSTRAP_REPORT.md
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage4_high_r2.metrics import compute_metrics

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 15: STATISTICAL SIGNIFICANCE & 2,000 BOOTSTRAPS")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    bm_path = os.path.join(out_dir, "stage6_benchmark_predictions.parquet")
    s4_bm_path = "results/stage4_high_r2/benchmark_predictions.parquet"

    df_bm = pd.read_parquet(bm_path)
    df_s4 = pd.read_parquet(s4_bm_path)

    y_true = df_bm['y_true'].values
    n = len(y_true)
    assert n == 976, f"Expected 976 mutations, found {n}"

    pred_s4 = df_s4['pred_ensemble'].values
    pred_s6_data = df_bm['pred_s6_data'].values
    pred_s6_cond = df_bm['pred_s6_cond'].values
    pred_s6_phys = df_bm['pred_s6_physics_residual'].values
    pred_s6_domain = df_bm['pred_s6_domain'].values
    pred_s6_final = df_bm['pred_s6_final_ensemble'].values

    models = {
        'Stage 4 MOE Baseline': pred_s4,
        'Stage 6 Data-Expanded': pred_s6_data,
        'Stage 6 Condition-Aware': pred_s6_cond,
        'Stage 6 Physics Residual': pred_s6_phys,
        'Stage 6 Domain-Generalized': pred_s6_domain,
        'Stage 6 Final Ensemble': pred_s6_final,
    }

    n_boot = 2000
    np.random.seed(42)
    boot_indices = np.random.randint(0, n, size=(n_boot, n))

    print(f"Running {n_boot} bootstrap resamples across {len(models)} models...")

    ci_records = []
    boot_metrics = {m: {'r': np.zeros(n_boot), 'R2': np.zeros(n_boot), 'mae': np.zeros(n_boot), 'rmse': np.zeros(n_boot)} for m in models}

    for m_name, y_pred in models.items():
        point_m = compute_metrics(y_true, y_pred)
        for b in range(n_boot):
            idx = boot_indices[b]
            y_b = y_true[idx]
            p_b = y_pred[idx]
            mb = compute_metrics(y_b, p_b)
            boot_metrics[m_name]['r'][b] = mb['r']
            boot_metrics[m_name]['R2'][b] = mb['R2']
            boot_metrics[m_name]['mae'][b] = mb['mae']
            boot_metrics[m_name]['rmse'][b] = mb['rmse']

        r_ci = np.percentile(boot_metrics[m_name]['r'], [2.5, 97.5])
        r2_ci = np.percentile(boot_metrics[m_name]['R2'], [2.5, 97.5])
        mae_ci = np.percentile(boot_metrics[m_name]['mae'], [2.5, 97.5])
        rmse_ci = np.percentile(boot_metrics[m_name]['rmse'], [2.5, 97.5])

        ci_records.append({
            'Model': m_name,
            'R2': point_m['R2'],
            'R2_ci_lower': r2_ci[0],
            'R2_ci_upper': r2_ci[1],
            'Pearson_r': point_m['r'],
            'r_ci_lower': r_ci[0],
            'r_ci_upper': r_ci[1],
            'MAE': point_m['mae'],
            'MAE_ci_lower': mae_ci[0],
            'MAE_ci_upper': mae_ci[1],
            'RMSE': point_m['rmse'],
            'RMSE_ci_lower': rmse_ci[0],
            'RMSE_ci_upper': rmse_ci[1],
        })

    df_ci = pd.DataFrame(ci_records)
    ci_csv = os.path.join(out_dir, "bootstrap_confidence_intervals.csv")
    df_ci.to_csv(ci_csv, index=False)
    print(f"Saved bootstrap CIs to: {ci_csv}")

    # Paired Hypothesis Tests vs Stage 4 MOE Baseline
    base_name = 'Stage 4 MOE Baseline'
    paired_records = []
    print("\nComputing Paired Hypothesis Tests (vs Stage 4 MOE):")
    print("-" * 90)

    for m_name in models:
        if m_name == base_name:
            continue
        diff_r2 = boot_metrics[m_name]['R2'] - boot_metrics[base_name]['R2']
        diff_r = boot_metrics[m_name]['r'] - boot_metrics[base_name]['r']
        diff_mae = boot_metrics[m_name]['mae'] - boot_metrics[base_name]['mae']
        diff_rmse = boot_metrics[m_name]['rmse'] - boot_metrics[base_name]['rmse']

        mean_dR2 = np.mean(diff_r2)
        ci_dR2 = np.percentile(diff_r2, [2.5, 97.5])
        p_val_r2 = np.mean(diff_r2 <= 0.0)

        mean_dr = np.mean(diff_r)
        ci_dr = np.percentile(diff_r, [2.5, 97.5])
        p_val_r = np.mean(diff_r <= 0.0)

        mean_dmae = np.mean(diff_mae)
        ci_dmae = np.percentile(diff_mae, [2.5, 97.5])
        p_val_mae = np.mean(diff_mae >= 0.0)

        mean_drmse = np.mean(diff_rmse)
        ci_drmse = np.percentile(diff_rmse, [2.5, 97.5])
        p_val_rmse = np.mean(diff_rmse >= 0.0)

        sig_flag = "YES (p < 0.05)" if p_val_r2 < 0.05 or p_val_mae < 0.05 else "NO"

        paired_records.append({
            'Model': m_name,
            'Delta_R2': mean_dR2,
            'Delta_R2_ci_lower': ci_dR2[0],
            'Delta_R2_ci_upper': ci_dR2[1],
            'p_value_R2': p_val_r2,
            'Delta_r': mean_dr,
            'Delta_r_ci_lower': ci_dr[0],
            'Delta_r_ci_upper': ci_dr[1],
            'p_value_r': p_val_r,
            'Delta_MAE': mean_dmae,
            'Delta_MAE_ci_lower': ci_dmae[0],
            'Delta_MAE_ci_upper': ci_dmae[1],
            'p_value_MAE': p_val_mae,
            'Delta_RMSE': mean_drmse,
            'Delta_RMSE_ci_lower': ci_drmse[0],
            'Delta_RMSE_ci_upper': ci_drmse[1],
            'p_value_RMSE': p_val_rmse,
            'Significant': sig_flag
        })

    df_paired = pd.DataFrame(paired_records)
    paired_csv = os.path.join(out_dir, "paired_significance_tests.csv")
    df_paired.to_csv(paired_csv, index=False)
    print(f"Saved paired significance tests to: {paired_csv}")

    # Generate Markdown Summary
    md_lines = [
        "# Stage 6 Statistical Significance & 2,000-Bootstrap Audit (Section 31)",
        "",
        "### 95% Confidence Intervals (2,000 Resamples)",
        "",
        "| Model | Zero-shot R² (95% CI) | Pearson r (95% CI) | MAE (95% CI) | RMSE (95% CI) |",
        "| :--- | :---: | :---: | :---: | :---: |"
    ]
    for r in ci_records:
        md_lines.append(f"| {r['Model']} | {r['R2']:.4f} [{r['R2_ci_lower']:.4f}, {r['R2_ci_upper']:.4f}] | {r['Pearson_r']:.4f} [{r['r_ci_lower']:.4f}, {r['r_ci_upper']:.4f}] | {r['MAE']:.4f} [{r['MAE_ci_lower']:.4f}, {r['MAE_ci_upper']:.4f}] | {r['RMSE']:.4f} [{r['RMSE_ci_lower']:.4f}, {r['RMSE_ci_upper']:.4f}] |")

    md_lines.extend([
        "",
        "### Paired Hypothesis Tests vs Stage 4 MOE Baseline (R² = 0.2249)",
        "",
        "| Model | ΔR² [95% CI] | p-value (R²) | Δr [95% CI] | ΔMAE [95% CI] | ΔRMSE [95% CI] | Significant |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    ])
    for p in paired_records:
        md_lines.append(f"| {p['Model']} | {p['Delta_R2']:+.4f} [{p['Delta_R2_ci_lower']:+.4f}, {p['Delta_R2_ci_upper']:+.4f}] | {p['p_value_R2']:.4f} | {p['Delta_r']:+.4f} [{p['Delta_r_ci_lower']:+.4f}, {p['Delta_r_ci_upper']:+.4f}] | {p['Delta_MAE']:+.4f} [{p['Delta_MAE_ci_lower']:+.4f}, {p['Delta_MAE_ci_upper']:+.4f}] | {p['Delta_RMSE']:+.4f} [{p['Delta_RMSE_ci_lower']:+.4f}, {p['Delta_RMSE_ci_upper']:+.4f}] | {p['Significant']} |")

    md_path = os.path.join(out_dir, "BOOTSTRAP_REPORT.md")
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"Saved BOOTSTRAP_REPORT.md to: {md_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
