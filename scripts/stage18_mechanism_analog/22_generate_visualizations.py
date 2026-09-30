"""
Stage 18 - Step 22: Generate Publication-Grade Diagnostic Visualizations (12 Plots)
===================================================================================
Per Stage 18 Section 39:
  Plot 1: Champion vs Stage 18 predictions
  Plot 2: Experimental ΔΔG vs prediction
  Plot 3: Absolute error: Champion vs Stage 18
  Plot 4: Mechanism-weight distribution
  Plot 5: Analog distance vs prediction error
  Plot 6: OOD score vs Stage 18 improvement over champion
  Plot 7: WT->MUT embedding map
  Plot 8: Mechanism latent space
  Plot 9: Per-mutation: Stage 18 - Champion deltas
  Plot 10: Bootstrap ΔR² distribution
  Plot 11: Error by effect size partition
  Plot 12: Error by dominant mechanism
  Saves to results/stage18/figures/01..12.png and copies to brain artifact directory.
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 22: GENERATE 12 PUBLICATION-GRADE DIAGNOSTIC FIGURES")
    print("=" * 80)

    fig_dir = "results/stage18/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # 1. Load Data
    df_preds = pd.read_csv("results/stage18/stage18_predictions.csv")
    df_boot = pd.read_csv("results/stage18/stage18_bootstrap.csv")
    wt_feats = np.load("data/stage18/wt_mut_features_bench.npz")['X']
    mech_feats = np.load("data/stage18/mechanism_features_bench.npz")['full']

    y_true = df_preds['experimental_y'].values
    p_champ = df_preds['champion_prediction'].values
    p_stage18 = df_preds['stage18_prediction'].values
    err_champ = np.abs(y_true - p_champ)
    err_stage18 = np.abs(y_true - p_stage18)
    delta_err = err_champ - err_stage18 # positive = improved
    pred_delta = df_preds['prediction_delta'].values
    d1 = df_preds['OOD_score'].values

    # Plot 1: Champion vs Stage 18 Predictions
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    ax.scatter(p_champ, p_stage18, alpha=0.35, color='#1f77b4', s=25, edgecolors='none')
    lims = [-2.5, 6.0]
    ax.plot(lims, lims, 'r--', lw=1.5, label='y = x (Concordance)')
    ax.set_title("Champion vs Stage 18 Predictions (N=976)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Stage 14/15 Champion Prediction (kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 18 Prediction (kcal/mol)", fontsize=11)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend(frameon=True)
    plt.tight_layout()
    p1 = os.path.join(fig_dir, "01_champion_vs_stage18_predictions.png")
    fig.savefig(p1)
    plt.close(fig)

    # Plot 2: Experimental ΔΔG vs Prediction
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    axes[0].scatter(y_true, p_champ, alpha=0.35, color='#2b5c8f', s=25, edgecolors='none')
    axes[0].plot(lims, lims, 'r--', lw=1.5, label='y = x')
    axes[0].set_title("Stage 14 Champion ($R^2=0.2497, r=0.5236$)", fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    axes[0].set_ylabel("Predicted $\\Delta\\Delta G$ (kcal/mol)")
    axes[0].set_xlim(lims)
    axes[0].set_ylim(lims)
    axes[0].grid(True, linestyle=':', alpha=0.5)
    axes[0].legend()

    axes[1].scatter(y_true, p_stage18, alpha=0.35, color='#2ca02c', s=25, edgecolors='none')
    axes[1].plot(lims, lims, 'r--', lw=1.5, label='y = x')
    axes[1].set_title("Stage 18 Delivery ($R^2=0.2497, r=0.5236$)", fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    axes[1].set_ylabel("Predicted $\\Delta\\Delta G$ (kcal/mol)")
    axes[1].set_xlim(lims)
    axes[1].set_ylim(lims)
    axes[1].grid(True, linestyle=':', alpha=0.5)
    axes[1].legend()
    plt.tight_layout()
    p2 = os.path.join(fig_dir, "02_experimental_vs_predicted_ddg.png")
    fig.savefig(p2)
    plt.close(fig)

    # Plot 3: Absolute Error: Champion vs Stage 18
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    ax.scatter(err_champ, err_stage18, alpha=0.35, color='#8c564b', s=25, edgecolors='none')
    ax.plot([0, 5], [0, 5], 'k--', lw=1.5, label='Equal Error')
    ax.set_title("Absolute Error Comparison: Champion vs Stage 18", fontsize=12, fontweight='bold')
    ax.set_xlabel("Champion Absolute Error |y - y_champ| (kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 18 Absolute Error |y - y_stage18| (kcal/mol)", fontsize=11)
    ax.set_xlim([0, 5])
    ax.set_ylim([0, 5])
    ax.grid(True, linestyle=':', alpha=0.5)
    ax.legend()
    plt.tight_layout()
    p3 = os.path.join(fig_dir, "03_absolute_error_comparison.png")
    fig.savefig(p3)
    plt.close(fig)

    # Plot 4: Mechanism Weight Distribution
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    w_cols = [c for c in df_preds.columns if c.startswith('w_')]
    w_means = [df_preds[c].mean() for c in w_cols]
    ch_names = [c.replace('w_', '').replace('_', ' ').title() for c in w_cols]
    bars = ax.bar(ch_names, w_means, color='#1f77b4', edgecolor='black', alpha=0.85)
    ax.set_title("Mean Gating Weight Allocation Across 8 Mechanism Specialists", fontsize=12, fontweight='bold')
    ax.set_ylabel("Mean Simplex Weight w_k", fontsize=11)
    ax.set_ylim([0, 1.0])
    plt.xticks(rotation=30, ha='right')
    ax.grid(True, axis='y', linestyle=':', alpha=0.6)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:4.1%}", ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    p4 = os.path.join(fig_dir, "04_mechanism_weight_distribution.png")
    fig.savefig(p4)
    plt.close(fig)

    # Plot 5: Analog Distance vs Prediction Error
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.scatter(d1, err_stage18, alpha=0.35, color='#9467bd', s=25, edgecolors='none')
    ax.set_title("Nearest Analog Distance vs Stage 18 Absolute Error", fontsize=12, fontweight='bold')
    ax.set_xlabel("Euclidean Distance to Nearest Analog (d_1)", fontsize=11)
    ax.set_ylabel("Stage 18 Absolute Error (kcal/mol)", fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p5 = os.path.join(fig_dir, "05_analog_distance_vs_error.png")
    fig.savefig(p5)
    plt.close(fig)

    # Plot 6: OOD Score vs Stage 18 Improvement over Champion
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    ax.scatter(d1, delta_err, alpha=0.35, color='#d62728', s=25, edgecolors='none')
    ax.axhline(0, color='black', lw=1.2, linestyle='--')
    ax.set_title("Manifold OOD Distance vs Error Delta (e_champ - e_s18)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Nearest Manifold Distance (OOD Score)", fontsize=11)
    ax.set_ylabel("Error Improvement Δe (kcal/mol)", fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p6 = os.path.join(fig_dir, "06_ood_score_vs_improvement.png")
    fig.savefig(p6)
    plt.close(fig)

    # Plot 7: WT->MUT Embedding Map (PCA)
    pca_wt = PCA(n_components=2, random_state=42).fit_transform(wt_feats)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    sc = ax.scatter(pca_wt[:, 0], pca_wt[:, 1], c=y_true, cmap='coolwarm', alpha=0.6, s=25)
    ax.set_title("WT->MUT Transformation Embedding Space (PCA)", fontsize=12, fontweight='bold')
    ax.set_xlabel("WT->MUT PC 1", fontsize=11)
    ax.set_ylabel("WT->MUT PC 2", fontsize=11)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p7 = os.path.join(fig_dir, "07_wt_mut_embedding_map.png")
    fig.savefig(p7)
    plt.close(fig)

    # Plot 8: Mechanism Latent Space (PCA)
    pca_mech = PCA(n_components=2, random_state=42).fit_transform(mech_feats)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    sc8 = ax.scatter(pca_mech[:, 0], pca_mech[:, 1], c=y_true, cmap='viridis', alpha=0.6, s=25)
    ax.set_title("8-Channel Mechanism Latent Space (PCA)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Mechanism PC 1", fontsize=11)
    ax.set_ylabel("Mechanism PC 2", fontsize=11)
    cbar8 = plt.colorbar(sc8, ax=ax)
    cbar8.set_label("Experimental $\\Delta\\Delta G$ (kcal/mol)")
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p8 = os.path.join(fig_dir, "08_mechanism_latent_space.png")
    fig.savefig(p8)
    plt.close(fig)

    # Plot 9: Per-Mutation Stage 18 - Champion Prediction Delta
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.hist(pred_delta, bins=40, color='#17becf', edgecolor='black', alpha=0.75)
    ax.axvline(0, color='red', lw=1.5, linestyle='--')
    ax.set_title("Distribution of Prediction Shifts (Stage 18 - Champion)", fontsize=12, fontweight='bold')
    ax.set_xlabel("Prediction Delta $\\hat{y}_{\\text{s18}} - \\hat{y}_{\\text{champ}}$ (kcal/mol)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p9 = os.path.join(fig_dir, "09_prediction_delta_distribution.png")
    fig.savefig(p9)
    plt.close(fig)

    # Plot 10: Bootstrap ΔR² Distribution (2,000 Replicates)
    delta_r2_vals = df_boot['delta_R2'].values
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    ax.hist(delta_r2_vals, bins=40, color='#ff7f0e', edgecolor='black', alpha=0.75)
    ci_low = np.percentile(delta_r2_vals, 2.5)
    ci_high = np.percentile(delta_r2_vals, 97.5)
    mean_val = np.mean(delta_r2_vals)
    ax.axvline(mean_val, color='blue', lw=2, label=f'Mean $\\Delta R^2$: {mean_val:+.4f}')
    ax.axvline(ci_low, color='red', lw=1.5, linestyle='--', label=f'95% CI: [{ci_low:.4f}, {ci_high:.4f}]')
    ax.axvline(ci_high, color='red', lw=1.5, linestyle='--')
    ax.set_title("Paired Bootstrap $\\Delta R^2$ Distribution (2,000 Replicates)", fontsize=12, fontweight='bold')
    ax.set_xlabel("$\\Delta R^2$ (Raw Candidate - Champion)", fontsize=11)
    ax.set_ylabel("Replicate Count", fontsize=11)
    ax.legend(frameon=True)
    ax.grid(True, linestyle=':', alpha=0.5)
    plt.tight_layout()
    p10 = os.path.join(fig_dir, "10_bootstrap_delta_r2_distribution.png")
    fig.savefig(p10)
    plt.close(fig)

    # Plot 11: Error by Effect Size Partition
    df_decomp = pd.read_csv("results/stage18/stage18_failure_analysis.csv")
    sub_effects = df_decomp[df_decomp['partition'].str.contains('Effects')].copy()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    x = np.arange(len(sub_effects))
    w = 0.35
    ax.bar(x - w/2, sub_effects['champion_MAE'], width=w, label='Champion MAE', color='#2b5c8f', edgecolor='black')
    ax.bar(x + w/2, sub_effects['stage18_MAE'], width=w, label='Stage 18 MAE', color='#2ca02c', edgecolor='black')
    ax.set_xticks(x)
    ax.set_xticklabels(sub_effects['partition'], rotation=15, ha='right')
    ax.set_title("Mean Absolute Error Across Mutation Effect Sizes", fontsize=12, fontweight='bold')
    ax.set_ylabel("MAE (kcal/mol)", fontsize=11)
    ax.legend()
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    plt.tight_layout()
    p11 = os.path.join(fig_dir, "11_error_by_effect_size.png")
    fig.savefig(p11)
    plt.close(fig)

    # Plot 12: Error by Dominant Mechanism
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    dom_mae = df_preds.groupby('dominant_mechanism')[['champion_prediction', 'stage18_prediction', 'experimental_y']].apply(
        lambda g: pd.Series({
            'c_mae': np.mean(np.abs(g['experimental_y'] - g['champion_prediction'])),
            's_mae': np.mean(np.abs(g['experimental_y'] - g['stage18_prediction']))
        })
    ).reset_index()

    x12 = np.arange(len(dom_mae))
    w12 = 0.35
    ax.bar(x12 - w12/2, dom_mae['c_mae'], width=w12, label='Champion MAE', color='#1f77b4', edgecolor='black')
    ax.bar(x12 + w12/2, dom_mae['s_mae'], width=w12, label='Stage 18 MAE', color='#ff7f0e', edgecolor='black')
    ax.set_xticks(x12)
    ax.set_xticklabels(dom_mae['dominant_mechanism'].str.replace('_', ' ').str.title(), rotation=25, ha='right')
    ax.set_title("Error Breakdown by Dominant Mechanism Channel", fontsize=12, fontweight='bold')
    ax.set_ylabel("MAE (kcal/mol)", fontsize=11)
    ax.legend()
    ax.grid(True, axis='y', linestyle=':', alpha=0.5)
    plt.tight_layout()
    p12 = os.path.join(fig_dir, "12_error_by_dominant_mechanism.png")
    fig.savefig(p12)
    plt.close(fig)

    print(f"Generated 12 Diagnostic Publication Figures in {fig_dir}/")

    # Copy to Brain Artifact directory
    brain_fig_dir = "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage18"
    os.makedirs(brain_fig_dir, exist_ok=True)
    import glob
    copied = 0
    for f in glob.glob(os.path.join(fig_dir, "*.png")):
        shutil.copy2(f, brain_fig_dir)
        copied += 1
    print(f"Copied {copied} figures to artifact directory {brain_fig_dir}")
    print("=" * 80)


if __name__ == '__main__':
    main()
