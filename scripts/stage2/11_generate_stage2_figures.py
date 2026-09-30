"""
Stage 2 - Step 11: Publication-Quality Visualization Suite
Generates the 9 mandatory figures under results/stage2/figures/:
  1. fig1_pred_vs_exp_benchmark.png
  2. fig2_residuals_distribution.png
  3. fig3_model_comparison_waterfall.png
  4. fig4_modality_ablation_comparison.png
  5. fig5_expanded_vs_benchmark_ddg_dist.png
  6. fig6_error_vs_structural_context.png
  7. fig7_error_by_mutation_class.png
  8. fig8_homology_ablation_comparison.png
  9. fig9_data_scaling_trajectory.png
"""

import os
import sys
os.environ['MPLCONFIGDIR'] = os.path.abspath('data/temp/matplotlib')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.stdout.reconfigure(line_buffering=True)

# Publication styling
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#2c3e50'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.color'] = '#2c3e50'
plt.rcParams['ytick.color'] = '#2c3e50'
plt.rcParams['grid.alpha'] = 0.3
plt.rcParams['grid.linestyle'] = '--'

def generate_all_figures():
    print("================================================================================")
    print("STAGE 2 - STEP 11: GENERATING 9 PUBLICATION-GRADE FIGURES")
    print("================================================================================")
    
    out_dir = "results/stage2/figures"
    os.makedirs(out_dir, exist_ok=True)
    
    # Load evaluation artifacts
    df_preds_bm = pd.read_csv("results/stage2/frozen_benchmark_predictions.csv")
    df_score = pd.read_csv("results/stage2/frozen_benchmark_scorecard.csv")
    df_mod = pd.read_csv("results/stage2/modality_ablation.csv")
    df_homol = pd.read_csv("results/stage2/homology_ablation.csv")
    df_scale = pd.read_csv("results/stage2/training_data_scaling.csv")
    df_err = pd.read_csv("results/stage2/error_analysis_stratification.csv")
    df_train = pd.read_csv("data/expanded/expanded_train_pool.csv")
    df_bm_raw = pd.read_csv("data/processed/pronab_derived_protein_dna_mutations.csv")
    df_phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")
    
    # Merge physics with benchmark predictions for structural context
    df_bm_full = pd.merge(df_preds_bm, df_phys_bm, on='canon_key', how='left')

    # --------------------------------------------------------------------------
    # Figure 1: Predicted vs Experimental DeltaDeltaG (Frozen 976 Benchmark)
    # --------------------------------------------------------------------------
    print("Generating Figure 1: Predicted vs Experimental ddG Scatter...")
    fig, ax = plt.subplots(figsize=(7, 6.5), dpi=300)
    y_t = df_preds_bm['true_ddg'].values
    y_p = df_preds_bm['predicted_ddg'].values
    
    r, _ = stats.pearsonr(y_t, y_p)
    rho, _ = stats.spearmanr(y_t, y_p)
    sse = np.sum((y_t - y_p) ** 2)
    sst = np.sum((y_t - np.mean(y_t)) ** 2)
    r2 = 1.0 - sse / max(1e-6, sst)
    mae = np.mean(np.abs(y_t - y_p))
    
    # Density scatter
    xy = np.vstack([y_t, y_p])
    z = stats.gaussian_kde(xy)(xy)
    idx = z.argsort()
    x, y, z = y_t[idx], y_p[idx], z[idx]
    
    sc = ax.scatter(x, y, c=z, s=35, cmap='viridis', alpha=0.85, edgecolors='none')
    cbar = plt.colorbar(sc, ax=ax, shrink=0.8, pad=0.03)
    cbar.set_label('Point Density', fontsize=10, color='#2c3e50')
    
    # Diagonal line
    lims = [-6.5, 4.0]
    ax.plot(lims, lims, 'k--', lw=1.5, alpha=0.7, label='Ideal Identity (y = x)')
    
    # Linear fit
    m, b = np.polyfit(y_t, y_p, 1)
    ax.plot(lims, [m*l + b for l in lims], color='#e74c3c', lw=2.0, label=f'Fit: y = {m:.2f}x + {b:.2f}')
    
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel('Experimental $\Delta\Delta G$ (kcal/mol)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Predicted $\Delta\Delta G$ (kcal/mol)', fontsize=12, fontweight='bold')
    ax.set_title('Stage 2 Unified Cross-Attention Model\nHeld-Out Frozen Benchmark (N=976)', fontsize=13, fontweight='bold', pad=12)
    
    stats_box = (
        f"Pearson $r = {r:.4f}$\n"
        f"Spearman $\\rho = {rho:.4f}$\n"
        f"$R^2 = {r2:.4f}$\n"
        f"MAE = {mae:.3f} kcal/mol"
    )
    ax.text(0.05, 0.95, stats_box, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8f9fa', edgecolor='#bdc3c7', alpha=0.9))
    
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_pred_vs_exp_benchmark.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 2: Residuals Distribution
    # --------------------------------------------------------------------------
    print("Generating Figure 2: Residuals Distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    residuals = df_preds_bm['residual'].values
    
    sns.histplot(residuals, bins=40, kde=True, color='#2980b9', ax=ax1, edgecolor='white')
    ax1.axvline(0, color='#e74c3c', linestyle='--', lw=1.8, label='Zero Error')
    ax1.axvline(np.mean(residuals), color='#27ae60', linestyle='-', lw=1.8, label=f'Mean = {np.mean(residuals):.3f}')
    ax1.set_xlabel('Residual: Experimental - Predicted (kcal/mol)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Mutation Count', fontsize=11, fontweight='bold')
    ax1.set_title('Residual Error Distribution', fontsize=12, fontweight='bold')
    ax1.legend(frameon=True)
    ax1.grid(True, alpha=0.3)
    
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.get_lines()[0].set_color('#2980b9')
    ax2.get_lines()[0].set_markersize(4.0)
    ax2.get_lines()[1].set_color('#e74c3c')
    ax2.get_lines()[1].set_linewidth(1.8)
    ax2.set_title('Normal Q-Q Plot of Residuals', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_residuals_distribution.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 3: Model Progression Comparison
    # --------------------------------------------------------------------------
    print("Generating Figure 3: Model Progression Comparison...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), dpi=300)
    
    model_names = [r['System_Phase'].replace(' (Stacking)', '').replace(' (EGNN + ESM + Relaxed)', '').replace(' (Expanded 1180 Training)', '') for _, r in df_score.iterrows()]
    r_vals = df_score['Pearson_r'].values
    r2_vals = df_score['R2'].values
    
    colors = ['#7f8c8d', '#3498db', '#2ecc71']
    bars1 = ax1.bar(model_names, r_vals, color=colors, width=0.55, edgecolor='#2c3e50', lw=1.2)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2., h + 0.008, f"{h:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Pearson Correlation ($r$)', fontsize=12, fontweight='bold')
    ax1.set_ylim(0, 0.65)
    ax1.set_title('Benchmark Generalization: Pearson $r$', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='x', rotation=15)
    ax1.grid(True, axis='y', alpha=0.3)

    bars2 = ax2.bar(model_names, r2_vals, color=colors, width=0.55, edgecolor='#2c3e50', lw=1.2)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2., h + 0.006, f"{h:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Coefficient of Determination ($R^2$)', fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 0.40)
    ax2.set_title('Benchmark Generalization: $R^2$', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='x', rotation=15)
    ax2.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_model_comparison_waterfall.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 4: Modality Ablation Suite
    # --------------------------------------------------------------------------
    print("Generating Figure 4: Modality Ablation Comparison...")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    
    y_pos = np.arange(len(df_mod))
    r_mods = df_mod['Pearson_r'].values
    labels = df_mod['Modality_Configuration'].values
    
    bar_colors = ['#95a5a6' if i < 4 else ('#3498db' if i < 8 else '#2ecc71') for i in range(len(df_mod))]
    bars = ax.barh(y_pos, r_mods, color=bar_colors, edgecolor='#2c3e50', lw=1.1, height=0.65)
    
    for i, (b, r_v) in enumerate(zip(bars, r_mods)):
        ax.text(r_v + 0.008, b.get_y() + b.get_height()/2., f"$r = {r_v:.4f}$",
                va='center', ha='left', fontsize=10, fontweight='bold')
                
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlabel('Pearson Correlation ($r$) on Frozen Benchmark', fontsize=12, fontweight='bold')
    ax.set_title('9-Level Modality Ablation Matrix on Held-Out Benchmark', fontsize=13, fontweight='bold', pad=12)
    ax.set_xlim(0, 0.65)
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_modality_ablation_comparison.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 5: Expanded Training Pool vs Benchmark ddG Distributions
    # --------------------------------------------------------------------------
    print("Generating Figure 5: ddG Distribution Comparison...")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    
    y_train = df_train['experimental_ddg_normalized'].values
    y_bench = df_bm_raw['DeltaDeltaG'].values
    
    sns.kdeplot(y_train, ax=ax, label=f'Expanded Training Pool (N={len(y_train)}, Mean={np.mean(y_train):.2f})',
                color='#e67e22', lw=2.2, fill=True, alpha=0.25)
    sns.kdeplot(y_bench, ax=ax, label=f'Frozen Benchmark Test Set (N={len(y_bench)}, Mean={np.mean(y_bench):.2f})',
                color='#2980b9', lw=2.2, fill=True, alpha=0.25)
                
    ax.axvline(0, color='gray', linestyle=':', lw=1.5)
    ax.set_xlabel('$\Delta\Delta G$ (kcal/mol, Normalized Convention)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Probability Density', fontsize=12, fontweight='bold')
    ax.set_title('Target Distribution Comparison: Expanded Train vs Frozen Benchmark', fontsize=13, fontweight='bold', pad=12)
    ax.legend(loc='upper right', frameon=True, fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_expanded_vs_benchmark_ddg_dist.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 6: Error vs Structural Context
    # --------------------------------------------------------------------------
    print("Generating Figure 6: Error vs Structural Context...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    
    abs_res = df_bm_full['abs_residual'].values
    min_dna_d = df_bm_full['Min_DNA_Distance_A'].clip(0, 25).values
    n_contacts = df_bm_full['N_contacts_total'].clip(0, 40).values
    
    sns.regplot(x=min_dna_d, y=abs_res, ax=ax1, color='#8e44ad',
                scatter_kws={'alpha': 0.45, 's': 25}, line_kws={'color': '#e74c3c', 'lw': 2})
    ax1.set_xlabel('Minimum Distance to DNA (Å)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Absolute Residual |Exp - Pred| (kcal/mol)', fontsize=11, fontweight='bold')
    ax1.set_title('Prediction Error vs Distance to DNA', fontsize=12, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    sns.regplot(x=n_contacts, y=abs_res, ax=ax2, color='#16a085',
                scatter_kws={'alpha': 0.45, 's': 25}, line_kws={'color': '#e74c3c', 'lw': 2})
    ax2.set_xlabel('Total Protein–DNA Heavy-Atom Contacts (≤4.5 Å)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Absolute Residual |Exp - Pred| (kcal/mol)', fontsize=11, fontweight='bold')
    ax2.set_title('Prediction Error vs DNA Contact Density', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_error_vs_structural_context.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 7: Error by Mutation Class
    # --------------------------------------------------------------------------
    print("Generating Figure 7: Error by Mutation Class...")
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    
    # Filter non-overall strata
    df_err_sub = df_err[df_err['Stratum'] != 'Overall Benchmark'].copy()
    y_pos = np.arange(len(df_err_sub))
    maes = df_err_sub['MAE'].values
    strata_labels = [f"{s} (N={n})" for s, n in zip(df_err_sub['Stratum'], df_err_sub['N'])]
    
    bars = ax.barh(y_pos, maes, color='#3498db', edgecolor='#2c3e50', lw=1.1, height=0.6)
    for b, mae_v in zip(bars, maes):
        ax.text(mae_v + 0.015, b.get_y() + b.get_height()/2., f"MAE = {mae_v:.3f}",
                va='center', ha='left', fontsize=10, fontweight='bold')
                
    ax.axvline(np.mean(df_preds_bm['abs_residual']), color='#e74c3c', linestyle='--', lw=1.5,
               label=f"Overall MAE = {np.mean(df_preds_bm['abs_residual']):.3f} kcal/mol")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(strata_labels, fontsize=10, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlabel('Mean Absolute Error (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_title('Post-Hoc Error Stratification Across Biophysical Subsets', fontsize=12, fontweight='bold', pad=12)
    ax.set_xlim(0, 1.2)
    ax.legend(loc='lower right', frameon=True)
    ax.grid(True, axis='x', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig7_error_by_mutation_class.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 8: Homology Ablation Comparison
    # --------------------------------------------------------------------------
    print("Generating Figure 8: Homology Ablation Comparison...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), dpi=300)
    
    exp_labels = ['Full Pool\n(N=1180, 258 PDBs)', 'Strict Non-Homologous\n<80% ID (N=820, 172 PDBs)']
    h_r = df_homol['Pearson_r'].values
    h_r2 = df_homol['R2'].values
    
    bars1 = ax1.bar(exp_labels, h_r, color=['#27ae60', '#2980b9'], width=0.5, edgecolor='#2c3e50', lw=1.2)
    for b in bars1:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width()/2., h + 0.008, f"$r = {h:.4f}$", ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Pearson Correlation ($r$)', fontsize=11, fontweight='bold')
    ax1.set_ylim(0, 0.65)
    ax1.set_title('Homology Ablation: Pearson $r$', fontsize=12, fontweight='bold')
    ax1.grid(True, axis='y', alpha=0.3)
    
    bars2 = ax2.bar(exp_labels, h_r2, color=['#27ae60', '#2980b9'], width=0.5, edgecolor='#2c3e50', lw=1.2)
    for b in bars2:
        h = b.get_height()
        ax2.text(b.get_x() + b.get_width()/2., h + 0.006, f"$R^2 = {h:.4f}$", ha='center', va='bottom', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Coefficient of Determination ($R^2$)', fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 0.40)
    ax2.set_title('Homology Ablation: $R^2$', fontsize=12, fontweight='bold')
    ax2.grid(True, axis='y', alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig8_homology_ablation_comparison.png"), dpi=300)
    plt.close()

    # --------------------------------------------------------------------------
    # Figure 9: Training-Data Scaling Trajectory
    # --------------------------------------------------------------------------
    print("Generating Figure 9: Training-Data Scaling Trajectory...")
    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    
    n_train_pts = df_scale['N_Train'].values
    r_scale = df_scale['Pearson_r'].values
    r2_scale = df_scale['R2'].values
    
    color1 = '#2980b9'
    ax1.plot(n_train_pts, r_scale, 'o-', color=color1, lw=2.2, markersize=8, label='Pearson $r$')
    ax1.set_xlabel('Number of Training Mutations (Expanded Pool)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Pearson Correlation ($r$)', color=color1, fontsize=11, fontweight='bold')
    ax1.tick_params(axis='y', labelcolor=color1)
    ax1.set_ylim(0.40, 0.65)
    
    for x_p, y_p in zip(n_train_pts, r_scale):
        ax1.annotate(f"{y_p:.4f}", (x_p, y_p), textcoords="offset points", xytext=(0,10), ha='center', fontweight='bold', color=color1)
        
    ax2 = ax1.twinx()
    color2 = '#e67e22'
    ax2.plot(n_train_pts, r2_scale, 's--', color=color2, lw=2.2, markersize=8, label='$R^2$')
    ax2.set_ylabel('Coefficient of Determination ($R^2$)', color=color2, fontsize=11, fontweight='bold')
    ax2.tick_params(axis='y', labelcolor=color2)
    ax2.set_ylim(0.15, 0.40)
    
    for x_p, y_p in zip(n_train_pts, r2_scale):
        ax2.annotate(f"{y_p:.4f}", (x_p, y_p), textcoords="offset points", xytext=(0,-15), ha='center', fontweight='bold', color=color2)
        
    ax1.set_title('Performance Scaling Across Training Data Regime\nEvaluated on Frozen 976 Benchmark', fontsize=12, fontweight='bold', pad=12)
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig9_data_scaling_trajectory.png"), dpi=300)
    plt.close()

    print(f"\nAll 9 publication figures successfully generated in: {out_dir}")

if __name__ == '__main__':
    generate_all_figures()
