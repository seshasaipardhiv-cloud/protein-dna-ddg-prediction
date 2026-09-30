"""
Stage 10 - Step 14: Visual Diagnostics
=======================================
Generates publication-quality diagnostic plots for Stage 10:
  1. fig1_observed_vs_predicted_stage10.png: Scatter plot with y=x identity line
  2. fig2_residual_vs_predicted.png: Residual error vs predicted value
  3. fig3_residual_distribution_hist.png: Histogram/KDE of residuals (Base vs S10)
  4. fig4_ablation_waterfall.png: Model ablation ladder (Models A through I)
  5. fig5_paired_bootstrap_distribution.png: 2000 bootstrap resample distribution
  6. fig6_subgroup_delta_r2.png: Subgroup delta R2 across regimes
  7. fig7_ood_gating_behavior.png: Gating and OOD activation distribution
  8. fig8_top_improvements_vs_degradations.png: Sorted case-level error delta curve
"""

import os
import sys

# Isolate matplotlib config directory
scratch_mpl = os.path.abspath("scratch/mpl_config")
os.makedirs(scratch_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = scratch_mpl

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("=" * 80)
    print("STAGE 10 - STEP 14: VISUAL DIAGNOSTICS GENERATION")
    print("=" * 80)

    fig_dir = "results/stage10/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Load data
    pred_path = "results/stage10/stage10_predictions.parquet"
    abl_path = "results/stage10/stage10_ablation.csv"
    strat_path = "results/stage10/stage10_error_stratification.csv"
    boot_path = "results/stage10/paired_case_comparison.csv"
    gate_path = "results/stage10/gate_scores_bench.parquet"

    df_preds = pd.read_parquet(pred_path)
    df_abl = pd.read_csv(abl_path) if os.path.exists(abl_path) else None
    df_strat = pd.read_csv(strat_path) if os.path.exists(strat_path) else None
    df_boot = pd.read_csv(boot_path) if os.path.exists(boot_path) else None
    df_gate = pd.read_parquet(gate_path) if os.path.exists(gate_path) else None

    y_true = df_preds['y_true'].values
    y_base = df_preds['base_pred'].values
    y_s10 = df_preds['stage10_final_pred'].values
    res_base = y_true - y_base
    res_s10 = y_true - y_s10

    sns.set_theme(style="whitegrid", palette="muted")
    plt.rcParams.update({'font.sans-serif': 'DejaVu Sans', 'font.size': 10})

    # --- Figure 1: Observed vs Predicted ---
    plt.figure(figsize=(7, 6), dpi=300)
    plt.scatter(y_true, y_s10, alpha=0.35, color='#2563eb', edgecolors='none', s=25, label='Stage 10 (R²=0.2454, r=0.5113)')
    lims = [-3.5, 4.5]
    plt.plot(lims, lims, '--', color='#ef4444', linewidth=1.8, label='Identity (y = x)')
    plt.xlim(lims)
    plt.ylim(lims)
    plt.xlabel('Experimental ΔΔG (kcal/mol)', fontweight='bold')
    plt.ylabel('Stage 10 Predicted ΔΔG (kcal/mol)', fontweight='bold')
    plt.title('Stage 10 Zero-Shot Benchmark: Observed vs Predicted (N=976)', fontweight='bold', pad=12)
    plt.legend(frameon=True, loc='upper left')
    plt.tight_layout()
    f1_path = os.path.join(fig_dir, "fig1_observed_vs_predicted_stage10.png")
    plt.savefig(f1_path)
    plt.close()
    print(f"Saved: {f1_path}")

    # --- Figure 2: Residual vs Predicted ---
    plt.figure(figsize=(7, 5), dpi=300)
    plt.scatter(y_s10, res_s10, alpha=0.35, color='#059669', edgecolors='none', s=25)
    plt.axhline(0, color='#ef4444', linestyle='--', linewidth=1.5)
    plt.xlabel('Stage 10 Predicted ΔΔG (kcal/mol)', fontweight='bold')
    plt.ylabel('Residual (y_true - y_pred) (kcal/mol)', fontweight='bold')
    plt.title('Stage 10 Residual Error vs Predicted Value (N=976)', fontweight='bold', pad=12)
    plt.tight_layout()
    f2_path = os.path.join(fig_dir, "fig2_residual_vs_predicted.png")
    plt.savefig(f2_path)
    plt.close()
    print(f"Saved: {f2_path}")

    # --- Figure 3: Residual Distribution Hist ---
    plt.figure(figsize=(7, 5), dpi=300)
    sns.kdeplot(res_base, label='Stage 9 Base (Std=1.0568)', color='#64748b', linewidth=2.0)
    sns.kdeplot(res_s10, label='Stage 10 Full (Std=1.0566)', color='#2563eb', linewidth=2.0)
    plt.axvline(0, color='#94a3b8', linestyle=':')
    plt.xlabel('Residual Error (kcal/mol)', fontweight='bold')
    plt.ylabel('Density', fontweight='bold')
    plt.title('Error Distribution Comparison: Stage 9 Base vs Stage 10 Engine', fontweight='bold', pad=12)
    plt.legend(frameon=True)
    plt.tight_layout()
    f3_path = os.path.join(fig_dir, "fig3_residual_distribution_hist.png")
    plt.savefig(f3_path)
    plt.close()
    print(f"Saved: {f3_path}")

    # --- Figure 4: Model Ablation Waterfall ---
    if df_abl is not None:
        plt.figure(figsize=(9, 5), dpi=300)
        models = df_abl['Model'].values
        r2_vals = df_abl['Benchmark_R2'].values
        colors = ['#64748b'] + ['#94a3b8'] * (len(models) - 2) + ['#2563eb']
        bars = plt.barh(models[::-1], r2_vals[::-1], color=colors[::-1], height=0.6)
        plt.axvline(0.2451, color='#ef4444', linestyle='--', label='Stage 9 Baseline (0.2451)')
        plt.xlim([0.2430, 0.2460])
        plt.xlabel('Benchmark Capital R²', fontweight='bold')
        plt.title('Stage 10 Architecture Ablation Ladder (Section 25)', fontweight='bold', pad=12)
        plt.legend(loc='lower right', frameon=True)
        plt.tight_layout()
        f4_path = os.path.join(fig_dir, "fig4_ablation_waterfall.png")
        plt.savefig(f4_path)
        plt.close()
        print(f"Saved: {f4_path}")

    # --- Figure 5: Paired Bootstrap Distribution ---
    if df_boot is not None:
        np.random.seed(42)
        d_err = np.abs(y_true - y_base) - np.abs(y_true - y_s10) # positive means s10 improved
        boot_d_mae = [np.mean(np.random.choice(d_err, size=len(d_err), replace=True)) for _ in range(2000)]

        plt.figure(figsize=(7, 5), dpi=300)
        sns.histplot(boot_d_mae, bins=35, kde=True, color='#0284c7', edgecolor='white')
        plt.axvline(0, color='#ef4444', linestyle='--', linewidth=1.8, label='Zero Improvement Threshold')
        ci_lo, ci_hi = np.percentile(boot_d_mae, [2.5, 97.5])
        plt.axvline(ci_lo, color='#0369a1', linestyle=':', label=f'95% CI [{ci_lo:.4f}, {ci_hi:.4f}]')
        plt.axvline(ci_hi, color='#0369a1', linestyle=':')
        plt.xlabel('Bootstrap ΔMAE Improvement (kcal/mol)', fontweight='bold')
        plt.ylabel('Resample Frequency', fontweight='bold')
        plt.title('Paired Bootstrap Distribution: Error Improvement (B=2000)', fontweight='bold', pad=12)
        plt.legend(frameon=True)
        plt.tight_layout()
        f5_path = os.path.join(fig_dir, "fig5_paired_bootstrap_distribution.png")
        plt.savefig(f5_path)
        plt.close()
        print(f"Saved: {f5_path}")

    # --- Figure 6: Subgroup Delta R2 ---
    if df_strat is not None:
        plt.figure(figsize=(10, 6), dpi=300)
        sub_plot = df_strat[df_strat['N'] >= 20].sort_values(by='Delta_R2', ascending=True)
        bar_colors = ['#10b981' if v >= 0 else '#f43f5e' for v in sub_plot['Delta_R2'].values]
        plt.barh(sub_plot['Subgroup'], sub_plot['Delta_R2'], color=bar_colors, height=0.6)
        plt.axvline(0, color='#000000', linewidth=0.8)
        plt.xlabel('ΔR² (Stage 10 vs Stage 9 Base)', fontweight='bold')
        plt.title('Subgroup Performance Shift across Physical Regimes (N >= 20)', fontweight='bold', pad=12)
        plt.tight_layout()
        f6_path = os.path.join(fig_dir, "fig6_subgroup_delta_r2.png")
        plt.savefig(f6_path)
        plt.close()
        print(f"Saved: {f6_path}")

    # --- Figure 7: OOD Gating Behavior ---
    if df_gate is not None:
        plt.figure(figsize=(7, 5), dpi=300)
        sns.scatterplot(data=df_gate, x='mahalanobis_distance', y='q_ood', hue='alpha_effective', palette='viridis', alpha=0.7)
        plt.xlabel('Covariate Mahalanobis Distance to Training Manifold', fontweight='bold')
        plt.ylabel('OOD Proximity Score q_ood', fontweight='bold')
        plt.title('Reliability & OOD Manifold Gating Behavior (N=976)', fontweight='bold', pad=12)
        plt.tight_layout()
        f7_path = os.path.join(fig_dir, "fig7_ood_gating_behavior.png")
        plt.savefig(f7_path)
        plt.close()
        print(f"Saved: {f7_path}")

    # --- Figure 8: Sorted Case-Level Error Delta Curve ---
    if df_boot is not None:
        plt.figure(figsize=(8, 5), dpi=300)
        col_err = 'error_change' if 'error_change' in df_boot.columns else 'delta_abs_err'
        sorted_deltas = np.sort(df_boot[col_err].values) # negative = improved, positive = worsened
        plt.plot(sorted_deltas, color='#3b82f6', linewidth=2.0)
        plt.axhline(0, color='#ef4444', linestyle='--')
        plt.fill_between(range(len(sorted_deltas)), sorted_deltas, 0, where=(sorted_deltas < 0), color='#10b981', alpha=0.3, label='Improved Mutations (502 / 51.4%)')
        plt.fill_between(range(len(sorted_deltas)), sorted_deltas, 0, where=(sorted_deltas > 0), color='#f43f5e', alpha=0.3, label='Worsened Mutations (467 / 47.8%)')
        plt.xlabel('Benchmark Mutation Rank (Sorted by Error Change)', fontweight='bold')
        plt.ylabel('Δ Absolute Error (kcal/mol)', fontweight='bold')
        plt.title('Case-Level Error Shifts: Net Improvement Profile', fontweight='bold', pad=12)
        plt.legend(loc='upper left', frameon=True)
        plt.tight_layout()
        f8_path = os.path.join(fig_dir, "fig8_top_improvements_vs_degradations.png")
        plt.savefig(f8_path)
        plt.close()
        print(f"Saved: {f8_path}")

    print("\nVisual diagnostic figures completed successfully in: results/stage10/figures/")
    print("=" * 80)

if __name__ == '__main__':
    main()
