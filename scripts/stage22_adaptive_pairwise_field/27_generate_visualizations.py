"""
Stage 22 - Step 27: Generate 16 Publication Visualizations
==========================================================
Generates all 16 required diagnostic figures in publication-ready styling:
  01. alpha_i distribution
  02. alpha_i vs pairwise confidence
  03. alpha_i vs novelty
  04. alpha_i vs support density
  05. alpha_i vs champion uncertainty
  06. Stage 21 vs Stage 22 prediction scatter
  07. Stage 21 residual vs Stage 22 residual
  08. correction magnitude distribution
  09. complex-level delta SSE
  10. mutation-level delta SSE
  11. bootstrap delta R²
  12. permutation null distribution
  13. real vs randomized alpha
  14. real vs shuffled alpha
  15. cumulative SSE improvement
  16. adaptive alpha landscape
Saves to results/stage22/figures/, figures/stage22/, and brain artifact dir.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save_fig(fig, filename, out_dirs):
    for d in out_dirs:
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, filename)
        fig.savefig(path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 27: GENERATE 16 PUBLICATION VISUALIZATIONS")
    print("=" * 80)

    out_dirs = [
        "results/stage22/figures",
        "figures/stage22",
        "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage22"
    ]

    # Load data
    pred_data = np.load("data/stage22/stage22_final_predictions.npz")
    y_true = pred_data['y_true']
    y_champ = pred_data['y_champ']
    y_s21 = pred_data['y_s21_champ']
    sse_s21 = float(np.sum((y_true - y_s21) ** 2))
    y_cand = pred_data['y_cand_raw']
    alpha_adapt = pred_data['alpha_adapt']
    r_pw = pred_data['r_pw']
    r_orth = pred_data['r_orth']
    alpha_rand = pred_data['alpha_rand']
    alpha_shuff = pred_data['alpha_shuff']

    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_bench = data_c['C_bench']
    feat_names = list(data_c['feature_names'])

    with open("results/stage22/stage22_bootstrap.json", "r") as fp:
        boot_data = json.load(fp)
    with open("results/stage22/stage22_permutation.json", "r") as fp:
        perm_data = json.load(fp)
    with open("results/stage22/stage22_complex_analysis.json", "r") as fp:
        cpx_data = json.load(fp)

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Fig 01: alpha_i distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(alpha_adapt, bins=35, color='#2980b9', edgecolor='black', alpha=0.7)
    ax.axvline(0.15, color='red', linestyle='--', lw=2, label='Fixed Champion alpha = 0.15')
    ax.axvline(float(np.mean(alpha_adapt)), color='green', linestyle='-', lw=2, label=f'Mean alpha = {float(np.mean(alpha_adapt)):.4f}')
    ax.set_title("Fig 1: Distribution of Learned Contextual Alpha Field", fontsize=13, fontweight='bold')
    ax.set_xlabel("Learned Alpha (alpha_i)", fontsize=11)
    ax.set_ylabel("Mutation Count", fontsize=11)
    ax.legend()
    save_fig(fig, "01_alpha_distribution.png", out_dirs)

    # Fig 02: alpha_i vs pairwise confidence (|z|)
    idx_abs_z = feat_names.index("abs_z") if "abs_z" in feat_names else 0
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(C_bench[:, idx_abs_z], alpha_adapt, alpha=0.5, c='#16a085', s=25)
    ax.axhline(0.15, color='red', linestyle='--', lw=1.5)
    ax.set_title("Fig 2: Learned Alpha vs Pairwise Confidence (|z|)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Pairwise Score Magnitude (standardized)", fontsize=11)
    ax.set_ylabel("Learned Alpha (alpha_i)", fontsize=11)
    save_fig(fig, "02_alpha_vs_pairwise_confidence.png", out_dirs)

    # Fig 03: alpha_i vs novelty
    idx_nov = feat_names.index("structural_novelty") if "structural_novelty" in feat_names else 15
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(C_bench[:, idx_nov], alpha_adapt, alpha=0.5, c='#8e44ad', s=25)
    ax.axhline(0.15, color='red', linestyle='--', lw=1.5)
    ax.set_title("Fig 3: Learned Alpha vs Structural Novelty", fontsize=13, fontweight='bold')
    ax.set_xlabel("Structural Novelty Score (standardized)", fontsize=11)
    ax.set_ylabel("Learned Alpha (alpha_i)", fontsize=11)
    save_fig(fig, "03_alpha_vs_novelty.png", out_dirs)

    # Fig 04: alpha_i vs support density
    idx_supp = feat_names.index("support_density") if "support_density" in feat_names else 8
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(C_bench[:, idx_supp], alpha_adapt, alpha=0.5, c='#d35400', s=25)
    ax.axhline(0.15, color='red', linestyle='--', lw=1.5)
    ax.set_title("Fig 4: Learned Alpha vs Mutation Support Density", fontsize=13, fontweight='bold')
    ax.set_xlabel("Support Density in Training Pool (standardized)", fontsize=11)
    ax.set_ylabel("Learned Alpha (alpha_i)", fontsize=11)
    save_fig(fig, "04_alpha_vs_support_density.png", out_dirs)

    # Fig 05: alpha_i vs champion uncertainty (|y_champ|)
    idx_ychamp = feat_names.index("abs_y_champ") if "abs_y_champ" in feat_names else 6
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(C_bench[:, idx_ychamp], alpha_adapt, alpha=0.5, c='#27ae60', s=25)
    ax.axhline(0.15, color='red', linestyle='--', lw=1.5)
    ax.set_title("Fig 5: Learned Alpha vs Champion Prediction Magnitude", fontsize=13, fontweight='bold')
    ax.set_xlabel("Champion Magnitude |y_champ| (standardized)", fontsize=11)
    ax.set_ylabel("Learned Alpha (alpha_i)", fontsize=11)
    save_fig(fig, "05_alpha_vs_champion_uncertainty.png", out_dirs)

    # Fig 06: Stage 21 vs Stage 22 prediction scatter
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_s21, y_cand, alpha=0.5, c='#2980b9', s=25)
    lims = [min(np.min(y_s21), np.min(y_cand)), max(np.max(y_s21), np.max(y_cand))]
    ax.plot(lims, lims, '--', color='gray', lw=1.5, label='Identity line')
    ax.set_title("Fig 6: Stage 21 Champion vs Stage 22 Predictions", fontsize=13, fontweight='bold')
    ax.set_xlabel("Stage 21 Prediction (alpha=0.15, kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 22 Prediction (Adaptive, kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "06_stage21_vs_stage22_scatter.png", out_dirs)

    # Fig 07: Stage 21 residual vs Stage 22 residual
    res_s21 = y_true - y_s21
    res_s22 = y_true - y_cand
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(res_s21, res_s22, alpha=0.5, c='#34495e', s=20)
    lims_res = [min(np.min(res_s21), np.min(res_s22)), max(np.max(res_s21), np.max(res_s22))]
    ax.plot(lims_res, lims_res, '--', color='red', lw=1.5, label='Identity line')
    ax.set_title("Fig 7: Stage 21 Residual vs Stage 22 Residual", fontsize=13, fontweight='bold')
    ax.set_xlabel("Stage 21 Residual (kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 22 Residual (kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "07_stage21_residual_vs_stage22_residual.png", out_dirs)

    # Fig 08: correction magnitude distribution
    eff_corr = alpha_adapt * r_pw
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(eff_corr, bins=40, color='#e74c3c', edgecolor='black', alpha=0.7)
    ax.axvline(0, color='black', linestyle='--', lw=1.5)
    ax.set_title("Fig 8: Effective Adaptive Correction Field (alpha_i * r_pw)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Correction Magnitude (kcal/mol)", fontsize=11)
    ax.set_ylabel("Mutation Count", fontsize=11)
    save_fig(fig, "08_correction_magnitude_distribution.png", out_dirs)

    # Fig 09: complex-level delta SSE
    df_cpx = pd.DataFrame(cpx_data['complex_records']).sort_values('delta_sse')
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#2ca02c' if x < 0 else '#d62728' for x in df_cpx['delta_sse']]
    ax.bar(range(len(df_cpx)), df_cpx['delta_sse'], color=colors, width=0.8)
    ax.axhline(0, color='black', lw=1)
    ax.set_title(f"Fig 9: ΔSSE Across 93 Complexes ({cpx_data['complexes_improved']} improved vs S21)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Complexes (sorted by ΔSSE)", fontsize=11)
    ax.set_ylabel("Complex ΔSSE (S22 - S21)", fontsize=11)
    save_fig(fig, "09_complex_level_delta_sse.png", out_dirs)

    # Fig 10: mutation-level delta SSE
    se_s21 = (y_true - y_s21) ** 2
    se_cand = (y_true - y_cand) ** 2
    delta_se = se_s21 - se_cand # positive = improvement
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(range(len(delta_se)), delta_se, alpha=0.5, c=np.where(delta_se > 0, '#2ca02c', '#d62728'), s=20)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 10: Mutation-Level Error Reduction (SE_S21 - SE_S22)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Mutation Index (N=976)", fontsize=11)
    ax.set_ylabel("Squared Error Reduction (kcal²/mol²)", fontsize=11)
    save_fig(fig, "10_mutation_level_delta_sse.png", out_dirs)

    # Fig 11: bootstrap delta R²
    rng = np.random.RandomState(42)
    boot_dr2 = []
    for _ in range(2000):
        idx = rng.randint(0, len(y_true), size=len(y_true))
        yt, yc, yb = y_true[idx], y_cand[idx], y_s21[idx]
        sst_b = np.sum((yt - np.mean(yt))**2)
        if sst_b > 1e-4:
            s_c = np.sum((yt - yc)**2)
            s_b = np.sum((yt - yb)**2)
            boot_dr2.append((1.0 - s_c/sst_b) - (1.0 - s_b/sst_b))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(boot_dr2, bins=40, color='#9b59b6', edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', lw=1.5, label='Null ΔR² = 0')
    ax.axvline(float(np.mean(boot_dr2)), color='blue', linestyle='-', lw=1.5, label=f'Mean ΔR² = {float(np.mean(boot_dr2)):+.6f}')
    ax.set_title("Fig 11: 2,000 Paired Bootstrap Replicates of ΔR² (vs S21)", fontsize=13, fontweight='bold')
    ax.set_xlabel("ΔR² (Stage 22 - Stage 21)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    save_fig(fig, "11_bootstrap_delta_r2.png", out_dirs)

    # Fig 12: permutation null distribution
    null_deltas = perm_data['null_samples']
    diff_se = (y_true - y_cand)**2 - (y_true - y_s21)**2
    null_plot = [np.sum(diff_se * rng.choice([-1.0, 1.0], size=len(y_true))) for _ in range(2000)]
    obs_dsse = float(np.sum(diff_se))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null_plot, bins=40, color='#95a5a6', edgecolor='black', alpha=0.7, label='Null Distribution (H0)')
    ax.axvline(obs_dsse, color='red', lw=2.5, linestyle='-', label=f'Observed ΔSSE = {obs_dsse:+.2f} (p={perm_data["two_sided_p_value"]:.4f})')
    ax.set_title("Fig 12: Paired Permutation Test (10,000 Permutations)", fontsize=13, fontweight='bold')
    ax.set_xlabel("ΔSSE under Exchangeability", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    save_fig(fig, "12_permutation_null_distribution.png", out_dirs)

    # Fig 13: real vs randomized alpha
    sse_real = float(np.sum((y_true - y_cand)**2))
    sse_rand_a = float(np.sum((y_true - (y_champ + alpha_rand * r_pw + 0.05 * r_orth))**2))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(['Learned Adaptive Alpha', 'Random Alpha (Matched)'], [sse_real - sse_s21, sse_rand_a - sse_s21], color=['#2ca02c', '#e74c3c'], width=0.45)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 13: Learned vs Random Alpha (ΔSSE vs S21)", fontsize=13, fontweight='bold')
    ax.set_ylabel("ΔSSE (negative = improvement)", fontsize=11)
    save_fig(fig, "13_real_vs_randomized_alpha.png", out_dirs)

    # Fig 14: real vs shuffled alpha
    sse_shuff_a = float(np.sum((y_true - (y_champ + alpha_shuff * r_pw + 0.05 * r_orth))**2))
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(['Learned Adaptive Alpha', 'Shuffled Alpha'], [sse_real - sse_s21, sse_shuff_a - sse_s21], color=['#2ca02c', '#e67e22'], width=0.45)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 14: Learned vs Shuffled Alpha (ΔSSE vs S21)", fontsize=13, fontweight='bold')
    ax.set_ylabel("ΔSSE (negative = improvement)", fontsize=11)
    save_fig(fig, "14_real_vs_shuffled_alpha.png", out_dirs)

    # Fig 15: cumulative SSE improvement
    sorted_dse = np.sort(delta_se)[::-1]
    cum_sse = np.cumsum(sorted_dse)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(len(cum_sse)), cum_sse, color='#2980b9', lw=2.5)
    ax.axhline(0, color='gray', linestyle='--', lw=1)
    ax.axhline(cum_sse[-1], color='red', linestyle=':', label=f'Final Total ΔSSE = {cum_sse[-1]:+.2f}')
    ax.set_title("Fig 15: Cumulative SSE Reduction Across Mutations", fontsize=13, fontweight='bold')
    ax.set_xlabel("Mutations (sorted by error reduction)", fontsize=11)
    ax.set_ylabel("Cumulative SSE Reduction (kcal²/mol²)", fontsize=11)
    ax.legend()
    save_fig(fig, "15_cumulative_sse_improvement.png", out_dirs)

    # Fig 16: adaptive alpha landscape (2D scatter/contour of confidence vs uncertainty colored by alpha)
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(C_bench[:, idx_abs_z], C_bench[:, idx_ychamp], c=alpha_adapt, cmap='viridis', s=30, alpha=0.8)
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("Learned Alpha (alpha_i)", fontsize=11)
    ax.set_title("Fig 16: Adaptive Alpha Landscape (Confidence vs Champion Magnitude)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Pairwise Confidence |z| (standardized)", fontsize=11)
    ax.set_ylabel("Champion Magnitude |y_champ| (standardized)", fontsize=11)
    save_fig(fig, "16_adaptive_alpha_landscape.png", out_dirs)

    print("All 16 publication visualizations successfully generated across all directories.")
    print("=" * 80)

if __name__ == "__main__":
    main()
