"""
Stage 4 - Step 14: Generate 11 Publication-Quality Figures
=========================================================
Generates all 11 required figures for the Stage 4 final report:
1. fig1_independent_test_scatter.png
2. fig2_dual_evaluation_comparison.png
3. fig3_directionality_contrast.png
4. fig4_sequence_identity_transfer.png
5. fig5_source_holdout_matrix.png
6. fig6_loss_weighting_ablation.png
7. fig7_calibration_curves.png
8. fig8_model_simplicity_tradeoff.png
9. fig9_independent_test_residuals.png
10. fig10_subgroup_performance.png
11. fig11_final_architecture_diagram.png

Output directory: results/stage4/figures/
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def setup_style():
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 11,
        'axes.labelsize': 12,
        'axes.titlesize': 13,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 10,
        'figure.titlesize': 14,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'axes.grid': True,
        'grid.alpha': 0.4,
        'grid.linestyle': '--'
    })

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 14: GENERATING 11 PUBLICATION FIGURES")
    print("=" * 75)

    setup_style()
    fig_dir = "results/stage4/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # Load data
    df_bm_preds = pd.read_csv("results/stage4/benchmark_predictions.csv")
    df_bm_score = pd.read_csv("results/stage4/final_frozen_benchmark_scorecard.csv")
    df_test_preds = pd.read_csv("results/stage4/independent_test_predictions.csv")
    df_test_score = pd.read_csv("results/stage4/independent_test_scorecard.csv")
    df_source = pd.read_csv("results/stage4/source_holdout_final.csv")
    df_weights = pd.read_csv("results/stage4/target_weighting_validation.csv")
    df_calib = pd.read_csv("results/stage4/calibration_validation.csv")
    df_dir = pd.read_csv("results/stage4/directionality_analysis.csv")
    df_simp = pd.read_csv("results/stage4/model_simplicity_comparison.csv")
    df_strat = pd.read_csv("results/stage4/independent_test_error_analysis.csv")

    # --------------------------------------------------------------------------
    # Fig 1: Independent Test Scatter (Pred vs Exp)
    # --------------------------------------------------------------------------
    print("Generating Figure 1: Independent Test Scatter...")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    y_true = df_test_preds['experimental_ddg_normalized'].values
    y_pred = df_test_preds['pred_Locked_Equal_Ensemble'].values

    r, _ = stats.pearsonr(y_true, y_pred)
    rho, _ = stats.spearmanr(y_true, y_pred)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - sse / sst
    mae = np.mean(np.abs(y_true - y_pred))

    sns.regplot(x=y_true, y=y_pred, ax=ax, color='#1f77b4',
                scatter_kws={'alpha': 0.7, 's': 45, 'edgecolor': 'white'},
                line_kws={'color': '#d62728', 'linewidth': 2, 'label': f'Fit (r = {r:.3f})'})

    # Unity line
    lims = [-3.8, 1.8]
    ax.plot(lims, lims, 'k--', alpha=0.6, label='Ideal Identity')
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r'Experimental $\Delta\Delta G$ (kcal/mol, Normalized)', fontweight='bold')
    ax.set_ylabel(r'Locked Ensemble Predicted $\Delta\Delta G$ (kcal/mol)', fontweight='bold')
    ax.set_title('Figure 1: Dual Evaluation — Truly Independent External Test Set (N=112)', fontweight='bold', pad=12)

    stats_box = f"N = {len(y_true)}\nPearson r = {r:.4f} [0.333, 0.683]\nSpearman ρ = {rho:.4f}\nR² = {r2:.4f}\nMAE = {mae:.4f} kcal/mol"
    ax.text(0.05, 0.95, stats_box, transform=ax.transAxes, verticalalignment='top',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='white', edgecolor='#cccccc', alpha=0.9))
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig1_independent_test_scatter.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 2: Dual Evaluation Comparison (Benchmark vs External Test)
    # --------------------------------------------------------------------------
    print("Generating Figure 2: Dual Evaluation Comparison...")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    eval_data = [
        {"Dataset": "Frozen Benchmark (976)", "Model": "Stage 2 Cross-Attn", "Pearson_r": 0.1082, "R2": -0.2240, "MAE": 0.9461},
        {"Dataset": "Frozen Benchmark (976)", "Model": "Locked Ensemble", "Pearson_r": 0.3190, "R2": 0.0572, "MAE": 0.8650},
        {"Dataset": "Independent External (112)", "Model": "Locked Ensemble", "Pearson_r": 0.5386, "R2": 0.2894, "MAE": 0.5713},
        {"Dataset": "Independent External (112)", "Model": "Best Single (C2)", "Pearson_r": 0.5627, "R2": 0.3141, "MAE": 0.5785}
    ]
    df_eval = pd.DataFrame(eval_data)

    palette = ['#aec7e8', '#1f77b4', '#2ca02c', '#98df8a']

    # Pearson r
    sns.barplot(data=df_eval, x='Dataset', y='Pearson_r', hue='Model', ax=axes[0], palette=['#7f7f7f', '#1f77b4', '#2ca02c'])
    axes[0].set_title('Pearson Correlation (r)', fontweight='bold')
    axes[0].set_ylabel('Pearson r')
    axes[0].set_ylim([0, 0.65])
    for p in axes[0].patches:
        h = p.get_height()
        if h > 0: axes[0].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h / 2), ha='center', color='white', fontweight='bold', fontsize=9)

    # R2
    sns.barplot(data=df_eval, x='Dataset', y='R2', hue='Model', ax=axes[1], palette=['#7f7f7f', '#1f77b4', '#2ca02c'])
    axes[1].set_title('Coefficient of Determination (R²)', fontweight='bold')
    axes[1].set_ylabel('R²')
    axes[1].set_ylim([-0.3, 0.4])
    axes[1].axhline(0, color='black', linestyle='--', alpha=0.5)
    for p in axes[1].patches:
        h = p.get_height()
        if not np.isnan(h) and abs(h) > 0.01:
            axes[1].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h / 2), ha='center', color='white', fontweight='bold', fontsize=9)

    # MAE
    sns.barplot(data=df_eval, x='Dataset', y='MAE', hue='Model', ax=axes[2], palette=['#7f7f7f', '#1f77b4', '#2ca02c'])
    axes[2].set_title('Mean Absolute Error (kcal/mol)', fontweight='bold')
    axes[2].set_ylabel('MAE (lower is better)')
    axes[2].set_ylim([0, 1.1])
    for p in axes[2].patches:
        h = p.get_height()
        if h > 0: axes[2].annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2., h / 2), ha='center', color='white', fontweight='bold', fontsize=9)

    for ax in axes:
        ax.set_xlabel('')
        if ax.get_legend(): ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3, frameon=True)
    plt.suptitle('Figure 2: Dual Generalization Benchmark vs Truly Independent Test Set', fontweight='bold', y=1.08)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_dual_evaluation_comparison.png"), bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 3: Directionality Contrast (Forward vs Reverse Pairs)
    # --------------------------------------------------------------------------
    print("Generating Figure 3: Directionality Contrast...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    is_rev = df_bm_preds['is_reverse_pair'].values

    # Forward
    yf = df_bm_preds.loc[~is_rev, 'DeltaDeltaG'].values
    pf = df_bm_preds.loc[~is_rev, 'pred_Locked_Equal_Ensemble'].values
    rf, _ = stats.pearsonr(yf, pf)
    r2f = 1.0 - np.sum((yf - pf)**2) / np.sum((yf - np.mean(yf))**2)
    sns.regplot(x=yf, y=pf, ax=ax1, color='#2ca02c',
                scatter_kws={'alpha': 0.6, 's': 30}, line_kws={'color': '#1b7837', 'linewidth': 2})
    ax1.plot([-4, 4], [-4, 4], 'k--', alpha=0.5)
    ax1.set_xlim([-4, 4])
    ax1.set_ylim([-4, 4])
    ax1.set_title(f'Forward Mutations (N=521)\nr = {rf:.4f} | R² = {r2f:.4f}', fontweight='bold')
    ax1.set_xlabel('Experimental ddG (kcal/mol)')
    ax1.set_ylabel('Predicted ddG (kcal/mol)')

    # Reverse
    yr = df_bm_preds.loc[is_rev, 'DeltaDeltaG'].values
    pr = df_bm_preds.loc[is_rev, 'pred_Locked_Equal_Ensemble'].values
    rr, _ = stats.pearsonr(yr, pr)
    r2r = 1.0 - np.sum((yr - pr)**2) / np.sum((yr - np.mean(yr))**2)
    sns.regplot(x=yr, y=pr, ax=ax2, color='#d62728',
                scatter_kws={'alpha': 0.6, 's': 30}, line_kws={'color': '#b2182b', 'linewidth': 2})
    ax2.plot([-4, 4], [-4, 4], 'k--', alpha=0.5)
    ax2.set_xlim([-4, 4])
    ax2.set_ylim([-4, 4])
    ax2.set_title(f'Reverse Pairs (N=455)\nr = {rr:.4f} | R² = {r2r:.4f} (Domain Anomaly)', fontweight='bold')
    ax2.set_xlabel('Experimental ddG (kcal/mol)')
    ax2.set_ylabel('Predicted ddG (kcal/mol)')

    plt.suptitle('Figure 3: Forensic Directionality Contrast on Frozen Benchmark', fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_directionality_contrast.png"), bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 4: Sequence Identity Transfer (Homology Drop)
    # --------------------------------------------------------------------------
    print("Generating Figure 4: Sequence Identity Transfer...")
    fig, ax = plt.subplots(figsize=(7, 4.8))
    df_fam = pd.read_csv("results/stage4/family_holdout_validation.csv")
    sns.barplot(data=df_fam, x='Grouping_Scheme', y='Pearson_r', ax=ax, palette='Blues_d')
    ax.set_title('Figure 4: Generalization Drop Across Sequence-Identity Holdouts', fontweight='bold', pad=12)
    ax.set_ylabel('Out-of-Fold Pearson r')
    ax.set_xlabel('Cross-Validation Partitioning Scheme')
    ax.set_ylim([0, 0.32])
    plt.xticks(rotation=15, ha='right')
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(f"r = {h:.4f}", (p.get_x() + p.get_width() / 2., h + 0.008), ha='center', fontweight='bold', fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig4_sequence_identity_transfer.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 5: Source Holdout Cross-Transfer Matrix
    # --------------------------------------------------------------------------
    print("Generating Figure 5: Source Holdout Matrix...")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sub_src = df_source[df_source['Model'].str.contains('Equal|C2')].copy()
    sns.barplot(data=sub_src, x='Experiment', y='Pearson_r', hue='Model', ax=ax, palette=['#1f77b4', '#ff7f0e'])
    ax.set_title('Figure 5: Leave-One-Source-Out Generalizability Across Experimental Origins', fontweight='bold', pad=12)
    ax.set_ylabel('Held-Out Source Pearson r')
    ax.set_xlabel('Holdout Cross-Validation Experiment')
    ax.axhline(0.20, color='gray', linestyle='--', label='Generalization Threshold (r=0.20)')
    ax.set_ylim([-0.05, 0.62])
    plt.xticks(rotation=20, ha='right')
    ax.legend(loc='upper right', frameon=True)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_source_holdout_matrix.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 6: Target Loss Weighting Comparison
    # --------------------------------------------------------------------------
    print("Generating Figure 6: Target Loss Weighting Comparison...")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    sns.barplot(data=df_weights, x='Loss_and_Weighting_Scheme', y='Pearson_r', ax=ax, palette='viridis')
    ax.set_title('Figure 6: Target Loss Weighting & Robust Loss Ablation (5-Fold CV)', fontweight='bold', pad=12)
    ax.set_ylabel('Internal OOF Pearson r')
    ax.set_xlabel('Loss and Weighting Scheme')
    ax.set_ylim([0, 0.40])
    plt.xticks(rotation=20, ha='right')
    for p in ax.patches:
        h = p.get_height()
        ax.annotate(f"{h:.4f}", (p.get_x() + p.get_width() / 2., h + 0.006), ha='center', fontweight='bold', fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig6_loss_weighting_ablation.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 7: Calibration Curves
    # --------------------------------------------------------------------------
    print("Generating Figure 7: Calibration Curves...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    df_oof = pd.read_csv("results/stage4/candidate_oof_predictions.csv")
    y_oof_true = df_oof['y_true'].values
    y_oof_pred = df_oof[['pred_C1', 'pred_C2', 'pred_C3', 'pred_C4']].mean(axis=1).values

    # Internal OOF Calibration
    ax1.scatter(y_oof_pred, y_oof_true, alpha=0.3, color='#1f77b4', s=20, label='OOF Predictions')
    # Linear calibration line: slope=0.738, int=-0.161
    x_grid = np.linspace(-3, 3, 100)
    ax1.plot(x_grid, 0.738 * x_grid - 0.161, color='#d62728', linewidth=2.5, label='Fitted Linear Scaler')
    ax1.plot([-4, 4], [-4, 4], 'k--', alpha=0.4, label='Identity')
    ax1.set_title('Internal Training OOF Calibration Fit', fontweight='bold')
    ax1.set_xlabel('Raw Predicted ddG (kcal/mol)')
    ax1.set_ylabel('True ddG (kcal/mol)')
    ax1.set_xlim([-3.5, 3.5])
    ax1.set_ylim([-3.5, 3.5])
    ax1.legend(loc='lower right')

    # Calibration comparison metrics bar
    sub_cal = df_calib[df_calib['Model'].str.contains('Equal')].copy()
    sns.barplot(data=sub_cal, x='Calibration_Method', y='R2', ax=ax2, palette='Set2')
    ax2.set_title('R² Improvement After GroupKFold Calibration', fontweight='bold')
    ax2.set_ylabel('R²')
    ax2.set_xlabel('')
    ax2.set_ylim([0, 0.14])
    plt.xticks(rotation=15, ha='right')
    for p in ax2.patches:
        h = p.get_height()
        ax2.annotate(f"R²={h:.4f}", (p.get_x() + p.get_width() / 2., h + 0.004), ha='center', fontweight='bold', fontsize=9)

    plt.suptitle('Figure 7: Post-Hoc Calibration Analysis (Internal Leakage-Free Validation)', fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig7_calibration_curves.png"), bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 8: Model Simplicity vs Performance Trade-Off
    # --------------------------------------------------------------------------
    print("Generating Figure 8: Model Simplicity Trade-Off...")
    fig, ax = plt.subplots(figsize=(7.5, 5))
    x_params = df_simp['Parameter_Count'].values
    y_r = df_simp['Benchmark_Pearson_r'].values
    models = df_simp['Architecture'].values

    colors = ['#d62728', '#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e']
    for xp, yr, m_name, col in zip(x_params, y_r, models, colors):
        ax.scatter(xp, yr, s=150, color=col, edgecolor='black', zorder=5)
        # Position annotations neatly
        offset_y = 0.015 if "Stage 2" not in m_name else -0.025
        ax.annotate(m_name.split(':')[0], (xp, yr + offset_y), ha='center', fontweight='bold', fontsize=9)

    ax.set_xscale('log')
    ax.set_title('Figure 8: Model Complexity vs Benchmark Correlation Trade-Off', fontweight='bold', pad=12)
    ax.set_xlabel('Model Parameter Count (Log Scale)', fontweight='bold')
    ax.set_ylabel('Benchmark Pearson Correlation (r)', fontweight='bold')
    ax.set_ylim([0.05, 0.45])
    ax.grid(True, which="both", ls="--", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig8_model_simplicity_tradeoff.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 9: Independent Test Residual Distribution & Q-Q Plot
    # --------------------------------------------------------------------------
    print("Generating Figure 9: Independent Test Residuals...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    residuals = df_test_preds['residual_Locked_Ensemble'].values

    # Histogram & KDE
    sns.histplot(residuals, kde=True, ax=ax1, color='#1f77b4', bins=18, stat='density')
    ax1.set_title(f'Residual Distribution\nMean = {np.mean(residuals):.3f}, Std = {np.std(residuals):.3f}', fontweight='bold')
    ax1.set_xlabel('Residual (Exp - Pred, kcal/mol)')
    ax1.set_ylabel('Density')
    ax1.axvline(0, color='red', linestyle='--', alpha=0.7)

    # Q-Q plot
    stats.probplot(residuals, dist="norm", plot=ax2)
    ax2.set_title('Normal Q-Q Plot of Test Residuals', fontweight='bold')
    ax2.get_lines()[0].set_color('#1f77b4')
    ax2.get_lines()[0].set_markersize(5)
    ax2.get_lines()[1].set_color('#d62728')
    ax2.get_lines()[1].set_linewidth(2)

    plt.suptitle('Figure 9: Residual Analysis on Truly Independent Test Set', fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig9_independent_test_residuals.png"), bbox_inches='tight')
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 10: Subgroup Performance Breakdown
    # --------------------------------------------------------------------------
    print("Generating Figure 10: Subgroup Performance Breakdown...")
    fig, ax = plt.subplots(figsize=(9, 5))
    sub_df = df_strat[~df_strat['Subgroup'].str.contains('All Independent')].copy()
    sns.barplot(data=sub_df, y='Subgroup', x='Pearson_r', ax=ax, palette='Blues_r')
    ax.set_title('Figure 10: Independent Test Performance Across Biochemical Subgroups', fontweight='bold', pad=12)
    ax.set_xlabel('Pearson Correlation (r)')
    ax.set_ylabel('')
    ax.set_xlim([-0.05, 0.75])
    for p in ax.patches:
        w = p.get_width()
        ax.annotate(f"r = {w:.3f}", (w + 0.015 if w >= 0 else w - 0.06, p.get_y() + p.get_height()/2.),
                    va='center', fontweight='bold', fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig10_subgroup_performance.png"))
    plt.close()

    # --------------------------------------------------------------------------
    # Fig 11: Final System Architecture Diagram
    # --------------------------------------------------------------------------
    print("Generating Figure 11: System Architecture Diagram...")
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis('off')

    # Draw diagram boxes
    box_blue = dict(boxstyle='round,pad=0.6', facecolor='#e6f2ff', edgecolor='#1f77b4', linewidth=1.5)
    box_orange = dict(boxstyle='round,pad=0.6', facecolor='#fff2e6', edgecolor='#ff7f0e', linewidth=1.5)
    box_green = dict(boxstyle='round,pad=0.6', facecolor='#e6ffe6', edgecolor='#2ca02c', linewidth=1.5)
    box_purple = dict(boxstyle='round,pad=0.8', facecolor='#f3e6ff', edgecolor='#9467bd', linewidth=2)

    # Input modalities
    ax.text(0.12, 0.85, 'Modality A\nESM-2 Embeddings\n(1,280 dims, Layer 6)\n[WT, Mut, Antisym Delta]', ha='center', va='center', bbox=box_blue, fontsize=10)
    ax.text(0.12, 0.50, 'Modality B\nInterface Physics\n(38 Curated Features)\n[Contacts, SASA, RIN]', ha='center', va='center', bbox=box_blue, fontsize=10)
    ax.text(0.12, 0.15, 'Modality C\nMutation Invariant\n(10 BioChem Features)\n[Charge, Hydro, BLOSUM]', ha='center', va='center', bbox=box_blue, fontsize=10)

    # Component Models
    ax.text(0.48, 0.85, 'Model C2: Corrected ESM + Physics XGBoost\n(w = 0.25 | 100 Trees, Depth 4)', ha='center', va='center', bbox=box_orange, fontsize=10)
    ax.text(0.48, 0.62, 'Model C3: ESM + Physics Small MLP\n(w = 0.25 | Linear(1318->128->64->1))', ha='center', va='center', bbox=box_orange, fontsize=10)
    ax.text(0.48, 0.38, 'Model C1: Physics-Only XGBoost\n(w = 0.25 | 100 Trees, Depth 4)', ha='center', va='center', bbox=box_orange, fontsize=10)
    ax.text(0.48, 0.15, 'Model C4: Mutation-Centric Invariant XGB\n(w = 0.25 | Structure-Free Descriptors)', ha='center', va='center', bbox=box_orange, fontsize=10)

    # Stacking meta-learner
    ax.text(0.85, 0.50, 'LOCKED FINAL MODEL (C5a)\n\nEqual Stacking Meta-Learner\nŷ = 0.25·(C1 + C2 + C3 + C4)\n\nLocked Parameters:\nNo benchmark tuning\nPre-registered weights\nZero leakage confirmed',
            ha='center', va='center', bbox=box_purple, fontsize=10, fontweight='bold')

    # Arrows
    arrow = dict(arrowstyle="->", color="#555555", lw=1.5)
    ax.annotate('', xy=(0.28, 0.85), xytext=(0.24, 0.85), arrowprops=arrow)
    ax.annotate('', xy=(0.28, 0.62), xytext=(0.24, 0.50), arrowprops=arrow)
    ax.annotate('', xy=(0.28, 0.38), xytext=(0.24, 0.50), arrowprops=arrow)
    ax.annotate('', xy=(0.28, 0.15), xytext=(0.24, 0.15), arrowprops=arrow)

    ax.annotate('', xy=(0.70, 0.55), xytext=(0.65, 0.85), arrowprops=arrow)
    ax.annotate('', xy=(0.70, 0.52), xytext=(0.65, 0.62), arrowprops=arrow)
    ax.annotate('', xy=(0.70, 0.48), xytext=(0.65, 0.38), arrowprops=arrow)
    ax.annotate('', xy=(0.70, 0.45), xytext=(0.65, 0.15), arrowprops=arrow)

    ax.set_title('Figure 11: Stage 4 Locked Multi-Modal Transfer Architecture (C5a)', fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig11_final_architecture_diagram.png"))
    plt.close()

    print(f"\n[SUCCESS] All 11 figures generated and saved to: {fig_dir}")

if __name__ == "__main__":
    main()
