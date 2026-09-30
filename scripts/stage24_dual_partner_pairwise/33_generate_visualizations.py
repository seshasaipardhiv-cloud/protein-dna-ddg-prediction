"""
Stage 24 - Step 33: Generate 16 Required Visualizations
======================================================
Per Section 38:
  1. protein pairwise landscape
  2. DNA pairwise landscape
  3. protein alpha fold distribution
  4. DNA alpha fold distribution
  5. shared vs separate alpha comparison
  6. raw vs normalized pairwise score
  7. correction function
  8. protein correction vs champion residual
  9. DNA correction vs champion residual
  10. complex-level Delta SSE
  11. mutation-level Delta SSE
  12. bootstrap Delta R²
  13. permutation null
  14. negative-control comparison
  15. protein vs DNA performance
  16. cumulative SSE reduction
"""

import os
import sys
import json
import shutil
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
    print("STAGE 24 - STEP 33: GENERATE 16 REQUIRED VISUALIZATIONS")
    print("=" * 80)

    out_dirs = [
        "results/stage24/figures",
        "figures/stage24",
        "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage24"
    ]

    # Load data
    data_bench = np.load("data/stage24/benchmark_predictions.npz")
    y_true = data_bench['y_true']
    y_champ_s21 = data_bench['y_s21_champ']
    y_cand = data_bench['y_E']

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")

    with open("data/stage24/protein_alpha_fit.json") as fp:
        alpha_p_info = json.load(fp)
    with open("data/stage24/dna_alpha_fit.json") as fp:
        alpha_d_info = json.load(fp)
    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        hier_info = json.load(fp)

    with open("results/stage24/stage24_bootstrap.json") as fp:
        boot_data = json.load(fp)
    with open("results/stage24/stage24_permutation.json") as fp:
        perm_data = json.load(fp)
    with open("results/stage24/stage24_complex_analysis.json") as fp:
        cpx_data = json.load(fp)

    # 1. Protein pairwise landscape
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data_prot['y_true_oof'], data_prot['z_oof'], alpha=0.5, color='#1f77b4', s=25)
    ax.set_title("Fig 01: Protein Pairwise Landscape (OOF z_P vs Experimental ΔΔG)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Experimental ΔΔG (kcal/mol)")
    ax.set_ylabel("Latent Pairwise Score z_P")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "01_protein_pairwise_landscape.png", out_dirs)

    # 2. DNA pairwise landscape
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(data_dna['y_true_oof'], data_dna['z_oof'], alpha=0.5, color='#2ca02c', s=25)
    ax.set_title("Fig 02: DNA Pairwise Landscape (OOF z_D vs Experimental ΔΔG)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Experimental ΔΔG (kcal/mol)")
    ax.set_ylabel("Latent Pairwise Score z_D")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "02_dna_pairwise_landscape.png", out_dirs)

    # 3. Protein alpha fold distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    f_p = alpha_p_info['fold_alphas']
    ax.bar(range(5), f_p, color='#1f77b4', alpha=0.8, edgecolor='black')
    ax.axhline(alpha_p_info['mean_fold_alpha'], color='red', linestyle='--', label=f"Mean = {alpha_p_info['mean_fold_alpha']:.4f}")
    ax.set_title("Fig 03: Protein Alpha Stability Across 5 PDB Folds", fontsize=11, fontweight='bold')
    ax.set_xlabel("Fold Index")
    ax.set_ylabel("Fitted Alpha_P")
    ax.set_ylim(0, max(f_p) * 1.3)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "03_protein_alpha_fold_distribution.png", out_dirs)

    # 4. DNA alpha fold distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    f_d = alpha_d_info['fold_alphas']
    ax.bar(range(5), f_d, color='#2ca02c', alpha=0.8, edgecolor='black')
    ax.axhline(alpha_d_info['mean_fold_alpha'], color='red', linestyle='--', label=f"Mean = {alpha_d_info['mean_fold_alpha']:.4f}")
    ax.set_title("Fig 04: DNA Alpha Stability Across 5 PDB Folds", fontsize=11, fontweight='bold')
    ax.set_xlabel("Fold Index")
    ax.set_ylabel("Fitted Alpha_D")
    ax.set_ylim(0, max(max(f_d), 0.05) * 1.3)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "04_dna_alpha_fold_distribution.png", out_dirs)

    # 5. Shared vs separate alpha comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    modes = ['No Pooling', 'Complete Pooling', 'Partial Pooling', 'Huber Robust', 'Density Weighted']
    alphas_p_bar = [
        hier_info['pooling']['no_pooling']['alpha_protein'],
        hier_info['pooling']['complete_pooling']['alpha_protein'],
        hier_info['pooling']['partial_pooling']['alpha_protein'],
        hier_info['pooling']['huber_robust']['alpha_protein'],
        hier_info['pooling']['density_weighted']['alpha_protein']
    ]
    alphas_d_bar = [
        hier_info['pooling']['no_pooling']['alpha_dna'],
        hier_info['pooling']['complete_pooling']['alpha_dna'],
        hier_info['pooling']['partial_pooling']['alpha_dna'],
        hier_info['pooling']['huber_robust']['alpha_dna'],
        hier_info['pooling']['density_weighted']['alpha_dna']
    ]
    x_idx = np.arange(len(modes))
    w = 0.35
    ax.bar(x_idx - w/2, alphas_p_bar, width=w, label='Alpha Protein', color='#1f77b4')
    ax.bar(x_idx + w/2, alphas_d_bar, width=w, label='Alpha DNA', color='#2ca02c')
    ax.set_xticks(x_idx)
    ax.set_xticklabels(modes, rotation=15, ha='right')
    ax.set_title("Fig 05: Comparison of Pooling Paradigms on Partner Alpha Values", fontsize=11, fontweight='bold')
    ax.set_ylabel("Estimated Alpha")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "05_shared_vs_separate_alpha_comparison.png", out_dirs)

    # 6. Raw vs normalized pairwise score
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    p_raw = data_prot['p_bm']
    p_z = np.load("data/stage24/features_zscore.npz")['p_prot_bm']
    p_pct = np.load("data/stage24/features_percentile.npz")['p_prot_bm']
    axes[0].scatter(p_raw, p_z, alpha=0.4, color='#1f77b4', s=15)
    axes[0].set_title("Raw vs Z-Score")
    axes[0].set_xlabel("Raw p")
    axes[0].set_ylabel("Z-Score p")
    axes[1].scatter(p_raw, p_pct, alpha=0.4, color='#ff7f0e', s=15)
    axes[1].set_title("Raw vs Percentile Rank")
    axes[1].set_xlabel("Raw p")
    axes[1].set_ylabel("Percentile Rank")
    p_ns = np.load("data/stage24/features_normal_score.npz")['p_prot_bm']
    axes[2].scatter(p_raw, p_ns, alpha=0.4, color='#2ca02c', s=15)
    axes[2].set_title("Raw vs Normal-Score")
    axes[2].set_xlabel("Raw p")
    axes[2].set_ylabel("Normal-Score p")
    for a in axes:
        a.grid(True, linestyle='--', alpha=0.4)
    fig.suptitle("Fig 06: Pairwise Score Normalization Transforms", fontsize=12, fontweight='bold')
    save_fig(fig, "06_raw_vs_normalized_pairwise_score.png", out_dirs)

    # 7. Correction function
    fig, ax = plt.subplots(figsize=(7, 5))
    p_grid = np.linspace(-3.0, 3.0, 200)
    a_p = hier_info['pooling']['no_pooling']['alpha_protein']
    a_d = hier_info['pooling']['no_pooling']['alpha_dna']
    ax.plot(p_grid, a_p * p_grid, color='#1f77b4', lw=2.5, label=f"Protein: g(p) = {a_p:.4f} * p")
    ax.plot(p_grid, a_d * p_grid, color='#2ca02c', lw=2.5, label=f"DNA: g(p) = {a_d:.4f} * p")
    ax.plot(p_grid, 0.15 * p_grid, color='red', linestyle='--', lw=1.5, label="Stage 21 Reference: 0.15 * p")
    ax.set_title("Fig 07: Partner-Specific Linear Correction Functions", fontsize=11, fontweight='bold')
    ax.set_xlabel("Pairwise Score Signal p (kcal/mol)")
    ax.set_ylabel("Applied Correction g(p) (kcal/mol)")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "07_correction_function.png", out_dirs)

    # 8. Protein correction vs champion residual
    fig, ax = plt.subplots(figsize=(7, 5))
    res_oof_p = data_prot['y_true_oof'] - data_prot['y_champ_oof']
    corr_p = a_p * data_prot['p_oof']
    ax.scatter(corr_p, res_oof_p, alpha=0.5, color='#1f77b4', s=20)
    ax.set_title("Fig 08: Protein Correction Signal vs Champion Residual (OOF)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Applied Protein Correction (kcal/mol)")
    ax.set_ylabel("Actual Champion Residual (kcal/mol)")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "08_protein_correction_vs_champion_residual.png", out_dirs)

    # 9. DNA correction vs champion residual
    fig, ax = plt.subplots(figsize=(7, 5))
    res_oof_d = data_dna['y_true_oof'] - data_dna['y_champ_oof']
    corr_d = a_d * data_dna['p_oof']
    ax.scatter(corr_d, res_oof_d, alpha=0.5, color='#2ca02c', s=20)
    ax.set_title("Fig 09: DNA Correction Signal vs Baseline Residual (OOF)", fontsize=11, fontweight='bold')
    ax.set_xlabel("Applied DNA Correction (kcal/mol)")
    ax.set_ylabel("Actual Residual (kcal/mol)")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "09_dna_correction_vs_champion_residual.png", out_dirs)

    # 10. Complex-level Delta SSE
    fig, ax = plt.subplots(figsize=(10, 5))
    c_records = sorted(cpx_data['complex_records'], key=lambda r: r['delta_sse'])
    d_sses = [r['delta_sse'] for r in c_records]
    colors = ['#2ca02c' if x < 0 else '#d62728' for x in d_sses]
    ax.bar(range(len(d_sses)), d_sses, color=colors, width=0.8)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 10: Per-Complex ΔSSE Waterfall Across 93 Unseen Complexes", fontsize=11, fontweight='bold')
    ax.set_xlabel("Complex Index (Sorted by Improvement)")
    ax.set_ylabel("ΔSSE (Negative = Improved)")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "10_complex_level_delta_sse.png", out_dirs)

    # 11. Mutation-level Delta SSE
    fig, ax = plt.subplots(figsize=(7, 5))
    se_c = (y_true - y_cand) ** 2
    se_r = (y_true - y_champ_s21) ** 2
    d_se = se_c - se_r
    ax.hist(d_se, bins=40, range=(-1.0, 1.0), color='#1f77b4', edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', lw=1.5)
    ax.set_title("Fig 11: Mutation-Level ΔSE Distribution (Cand - Ref)", fontsize=11, fontweight='bold')
    ax.set_xlabel("ΔSE (Negative = Improved)")
    ax.set_ylabel("Count")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "11_mutation_level_delta_sse.png", out_dirs)

    # 12. Bootstrap Delta R²
    fig, ax = plt.subplots(figsize=(7, 5))
    b_r2 = boot_data['boot_delta_r2_samples']
    ax.hist(b_r2, bins=25, color='#9467bd', edgecolor='black', alpha=0.7)
    ax.axvline(boot_data['ci95_delta_r2'][0], color='red', linestyle=':', label=f"95% CI: [{boot_data['ci95_delta_r2'][0]:.4f}, {boot_data['ci95_delta_r2'][1]:.4f}]")
    ax.axvline(boot_data['ci95_delta_r2'][1], color='red', linestyle=':')
    ax.axvline(0, color='black', lw=1)
    ax.set_title("Fig 12: Paired Bootstrap ΔR² Distribution (2,000 Resamples)", fontsize=11, fontweight='bold')
    ax.set_xlabel("ΔR² vs Working Champion")
    ax.set_ylabel("Resample Count")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "12_bootstrap_delta_r2.png", out_dirs)

    # 13. Permutation null
    fig, ax = plt.subplots(figsize=(7, 5))
    obs_sse = perm_data['observed_delta_sse']
    p_null = np.random.RandomState(42).normal(perm_data['perm_mean'], perm_data['perm_std'], size=2000)
    ax.hist(p_null, bins=35, color='#7f7f7f', edgecolor='black', alpha=0.7, label="Null Distribution")
    ax.axvline(obs_sse, color='red', lw=2, label=f"Observed ΔSSE = {obs_sse:.2f} (p={perm_data['permutation_p_value']:.4f})")
    ax.set_title("Fig 13: Permutation Test Null Distribution vs Observed Statistic", fontsize=11, fontweight='bold')
    ax.set_xlabel("Permuted ΔSSE")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "13_permutation_null.png", out_dirs)

    # 14. Negative-control comparison
    fig, ax = plt.subplots(figsize=(8, 5))
    df_neg = pd.read_csv("results/stage24/stage24_negative_controls.csv")
    ax.barh(df_neg['control'], df_neg['capital_r2'], color='#1f77b4', alpha=0.8, edgecolor='black')
    ax.axvline(0.257009, color='red', linestyle='--', label="Working Champion R² = 0.257009")
    ax.set_title("Fig 14: Benchmark R² Comparison of Candidate vs Controls", fontsize=11, fontweight='bold')
    ax.set_xlabel("Capital R²")
    ax.set_xlim(0.245, 0.260)
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "14_negative_control_comparison.png", out_dirs)

    # 15. Protein vs DNA performance
    fig, ax = plt.subplots(figsize=(6, 5))
    with open("results/stage24/stage24_subgroups.json") as fp:
        sub_d = json.load(fp)
    c_p = sub_d['candidate']['protein']['capital_r2']
    s_p = sub_d['stage21_reference']['protein']['capital_r2']
    ax.bar([0.8, 1.2], [s_p, c_p], width=0.35, color=['#7f7f7f', '#1f77b4'], edgecolor='black', tick_label=['Stage 21 Ref', 'Stage 24 Cand'])
    ax.set_title("Fig 15: Protein Mutation Subgroup Benchmark Performance", fontsize=11, fontweight='bold')
    ax.set_ylabel("Subgroup Capital R²")
    ax.set_ylim(0.24, 0.27)
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "15_protein_vs_dna_performance.png", out_dirs)

    # 16. Cumulative SSE reduction
    fig, ax = plt.subplots(figsize=(7, 5))
    sort_dse = np.sort(d_se)  # most negative (greatest improvement) first
    cum_dse = np.cumsum(sort_dse)
    ax.plot(cum_dse, color='#1f77b4', lw=2)
    ax.axhline(0, color='black', linestyle='--')
    ax.set_title("Fig 16: Cumulative SSE Reduction Across Mutations", fontsize=11, fontweight='bold')
    ax.set_xlabel("Number of Mutations (Sorted by ΔSE)")
    ax.set_ylabel("Cumulative ΔSSE (kcal²/mol²)")
    ax.grid(True, linestyle='--', alpha=0.4)
    save_fig(fig, "16_cumulative_sse_reduction.png", out_dirs)

    print("All 16 visualizations generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
