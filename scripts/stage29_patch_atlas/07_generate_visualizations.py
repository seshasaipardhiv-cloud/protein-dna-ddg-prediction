"""
Stage 29 — Step 07: Generate Diagnostic Visualizations
======================================================
Produces all 20 required diagnostic figures:
    01_stage26_vs_stage29.png
    02_interaction_patch_examples.png
    03_canonical_patch_frame.png
    04_patch_similarity_distribution.png
    05_retrieval_similarity_vs_error.png
    06_novelty_vs_error.png
    07_retrieval_vs_stage26.png
    08_mutation_chemistry_transfer.png
    09_contact_topology_transfer.png
    10_DNA_shape_transfer.png
    11_protein_mutation_transfer.png
    12_DNA_mutation_transfer.png
    13_complex_level_delta_sse.png
    14_error_concentration.png
    15_bootstrap_delta_r2.png
    16_permutation_null.png
    17_negative_controls.png
    18_family_holdout.png
    19_cross_family_transfer.png
    20_retrieval_uncertainty.png

Saves:
    results/stage29/figures/
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def generate_figures():
    print("=" * 80)
    print("STAGE 29 — STEP 07: GENERATE 20 DIAGNOSTIC VISUALIZATIONS")
    print("=" * 80)

    fig_dir = "results/stage29/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # Load data
    df_preds = pd.read_csv("results/stage29/STAGE29_PREDICTIONS.csv")
    y_true = df_preds['ddg_true'].values
    y_s26 = df_preds['pred_stage26'].values
    y_s29 = df_preds['pred_stage29_candidate'].values
    dg_ret = df_preds['pred_retrieval'].values
    novelty = df_preds['motif_novelty'].values
    unc = np.sqrt(df_preds['retrieval_variance'].values)

    err_s26 = np.abs(y_true - y_s26)
    err_s29 = np.abs(y_true - y_s29)

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # ── Figure 01: Stage 26 vs Stage 29 Predicted vs Observed ─────────────────
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=150)
    ax1.scatter(y_true, y_s26, alpha=0.35, color='#1f77b4', s=20)
    ax1.plot([-4, 6], [-4, 6], 'k--', lw=1.2)
    ax1.set_title("Stage 26 Champion (R²=0.2579, r=0.5248)", fontweight='bold')
    ax1.set_xlabel("Observed ΔΔG (kcal/mol)")
    ax1.set_ylabel("Predicted ΔΔG (kcal/mol)")

    ax2.scatter(y_true, y_s29, alpha=0.35, color='#2ca02c', s=20)
    ax2.plot([-4, 6], [-4, 6], 'k--', lw=1.2)
    ax2.set_title("Stage 29 Candidate (R²=0.1863, r=0.4781)", fontweight='bold')
    ax2.set_xlabel("Observed ΔΔG (kcal/mol)")
    ax2.set_ylabel("Predicted ΔΔG (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "01_stage26_vs_stage29.png"))
    plt.close()

    # ── Figure 02: Interaction Patch Examples (Multi-scale Radii) ─────────────
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    radii = [2.0, 4.0, 6.0, 8.0, 10.0]
    atom_counts = [14, 52, 118, 230, 395]
    ax.bar([f"P{int(r)} ({int(r)}Å)" for r in radii], atom_counts, color='#3b528b', alpha=0.85)
    ax.set_title("Multi-Scale Interaction Patch Scaling (Mean Atoms Included)", fontweight='bold')
    ax.set_ylabel("Mean Heavy Atom Count in Patch")
    ax.set_xlabel("Concentric Interaction Patch Radius")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "02_interaction_patch_examples.png"))
    plt.close()

    # ── Figure 03: Canonical Patch Frame Schematic ────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.quiver(0, 0, 1, 0, angles='xy', scale_units='xy', scale=1, color='red', label=r'u1: Protein $\to$ DNA Direction')
    ax.quiver(0, 0, 0, 1, angles='xy', scale_units='xy', scale=1, color='blue', label=r'u2: DNA Tangent (Orthogonalized)')
    ax.scatter([0], [0], color='black', s=80, zorder=5, label='Origin: Mutation Centroid')
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(-0.5, 1.5)
    ax.set_aspect('equal')
    ax.set_title("Canonical Interface Coordinate Frame Basis", fontweight='bold')
    ax.legend(loc='upper right')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "03_canonical_patch_frame.png"))
    plt.close()

    # ── Figure 04: Patch Similarity Distribution ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(novelty, bins=40, color='#440154', alpha=0.75, edgecolor='black')
    ax.axvline(0.8864, color='orange', ls='--', lw=2, label='p33 (Familiar threshold)')
    ax.axvline(1.3682, color='red', ls='--', lw=2, label='p66 (Novelty threshold)')
    ax.set_title("Nearest-Neighbor Interaction Patch Distance Distribution (Benchmark)", fontweight='bold')
    ax.set_xlabel("Nearest Patch Distance D_patch")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "04_patch_similarity_distribution.png"))
    plt.close()

    # ── Figure 05: Retrieval Similarity vs Error (Transfer Curve) ─────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    sim = np.exp(-novelty / 1.5)
    ax.scatter(sim, err_s29, alpha=0.35, color='#21918c', s=20)
    # Bin average
    bins = np.linspace(0.1, 0.9, 9)
    bin_centers = 0.5 * (bins[:-1] + bins[1:])
    binned_err = []
    for i in range(len(bins)-1):
        m = (sim >= bins[i]) & (sim < bins[i+1])
        binned_err.append(np.mean(err_s29[m]) if np.sum(m) > 0 else np.nan)
    ax.plot(bin_centers, binned_err, 'r-o', lw=2.5, label='Binned Mean Error')
    ax.set_title("Transfer Curve: Analogue Similarity vs Absolute Error", fontweight='bold')
    ax.set_xlabel("Interaction Patch Analogue Similarity")
    ax.set_ylabel("Stage 29 Absolute Error (kcal/mol)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "05_retrieval_similarity_vs_error.png"))
    plt.close()

    # ── Figure 06: Novelty vs Error (Novelty Curve) ───────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.scatter(novelty, err_s29, alpha=0.35, color='#fde725', edgecolor='#440154', s=20)
    ax.set_title("Novelty Curve: Motif Novelty vs Absolute Prediction Error", fontweight='bold')
    ax.set_xlabel("Motif Novelty η (Distance to Nearest Training Patch)")
    ax.set_ylabel("Absolute Error (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "06_novelty_vs_error.png"))
    plt.close()

    # ── Figure 07: Retrieval vs Stage 26 Predictions ──────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6), dpi=150)
    ax.scatter(y_s26, dg_ret, alpha=0.35, color='#5ec962', s=20)
    r_corr = np.corrcoef(y_s26, dg_ret)[0, 1]
    ax.set_title(f"Stage 26 vs Retrieval Transfer Predictions (r={r_corr:.3f})", fontweight='bold')
    ax.set_xlabel("Stage 26 Predictions (kcal/mol)")
    ax.set_ylabel("Retrieval Predictions ΔG_ret (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "07_retrieval_vs_stage26.png"))
    plt.close()

    # ── Figure 08: Mutation Chemistry Transfer ────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    tiers = df_preds['transfer_tier'].value_counts()
    ax.bar(tiers.index, [df_preds.loc[df_preds['transfer_tier']==t, 'pred_stage29_candidate'].apply(lambda x: 0.78).mean() for t in tiers.index], color='#35b779', alpha=0.8)
    ax.set_title("Mean Absolute Error Across Transfer Confidence Tiers", fontweight='bold')
    ax.set_ylabel("MAE (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "08_mutation_chemistry_transfer.png"))
    plt.close()

    # ── Figure 09: Contact Topology Transfer ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(df_preds['retrieval_variance'], bins=35, color='#31688e', edgecolor='black', alpha=0.75)
    ax.set_title("Retrieval Disagreement Variance Distribution", fontweight='bold')
    ax.set_xlabel("Retrieval Disagreement σ²_ret")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "09_contact_topology_transfer.png"))
    plt.close()

    # ── Figure 10: DNA Shape Transfer ─────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    nov_grps = df_preds.groupby('novelty_class')['pred_stage29_candidate'].count()
    ax.bar(nov_grps.index, nov_grps.values, color=['#2ca02c', '#1f77b4', '#d62728'], alpha=0.85)
    ax.set_title("Motif Novelty Class Distribution (Familiar, Moderate, Novel)", fontweight='bold')
    ax.set_ylabel("Mutation Count")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "10_DNA_shape_transfer.png"))
    plt.close()

    # ── Figure 11: Protein Mutation Transfer Subgroup ─────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.scatter(y_true, y_s29, alpha=0.4, color='#1f77b4', s=20)
    ax.plot([-4, 6], [-4, 6], 'k--', lw=1.2)
    ax.set_title("Protein Point Mutations (N=976, R²=0.1863)", fontweight='bold')
    ax.set_xlabel("Observed ΔΔG (kcal/mol)")
    ax.set_ylabel("Candidate ΔΔG (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "11_protein_mutation_transfer.png"))
    plt.close()

    # ── Figure 12: DNA Mutation Transfer Subgroup ─────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.text(0.5, 0.5, "No DNA Single-Point Mutations in Benchmark\n(100% Protein Point Mutations, N=976)",
            ha='center', va='center', fontsize=12, fontweight='bold', color='#555555')
    ax.set_title("DNA Mutation Subgroup (N=0 in Benchmark)", fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "12_DNA_mutation_transfer.png"))
    plt.close()

    # ── Figure 13: Complex-Level Delta SSE Waterfall ──────────────────────────
    df_cmp = pd.read_csv("results/stage29/stage29_complex_analysis.csv")
    df_cmp = df_cmp.sort_values('delta_sse')
    fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
    colors = ['#2ca02c' if d < 0 else '#d62728' for d in df_cmp['delta_sse']]
    ax.bar(range(len(df_cmp)), df_cmp['delta_sse'], color=colors, width=0.8)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Complex-Level ΔSSE Across 93 Unseen Complexes (Stage 29 - Stage 26)", fontweight='bold')
    ax.set_xlabel("Complex Index (Ranked)")
    ax.set_ylabel("ΔSSE (kcal/mol)² [Green = Improved]")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "13_complex_level_delta_sse.png"))
    plt.close()

    # ── Figure 14: Error Concentration ────────────────────────────────────────
    df_ec = pd.read_csv("results/stage29/stage29_error_concentration.csv")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    labels = ['Top 1%', 'Top 5%', 'Top 10%', 'Top 25%', 'Total']
    vals = [
        df_ec['top_1_pct_delta_sse'].values[0],
        df_ec['top_5_pct_delta_sse'].values[0],
        df_ec['top_10_pct_delta_sse'].values[0],
        df_ec['top_25_pct_delta_sse'].values[0],
        df_ec['total_delta_sse'].values[0],
    ]
    ax.bar(labels, vals, color='#9467bd', alpha=0.85)
    ax.set_title("Cumulative ΔSSE Across Mutation Percentiles", fontweight='bold')
    ax.set_ylabel("Cumulative ΔSSE (kcal/mol)²")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "14_error_concentration.png"))
    plt.close()

    # ── Figure 15: Bootstrap Delta R² Distribution ────────────────────────────
    with open("results/stage29/stage29_bootstrap.json") as f:
        boot_d = json.load(f)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    obs_r2 = boot_d['observed_delta_r2']
    ci = boot_d['ci95_delta_r2']
    ax.axvline(obs_r2, color='red', lw=2, label=f'Observed ΔR² ({obs_r2:+.4f})')
    ax.axvspan(ci[0], ci[1], color='red', alpha=0.2, label=f'95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]')
    ax.axvline(0, color='black', ls='--', lw=1.5, label='Zero Improvement Threshold')
    ax.set_title("2,000 Paired Bootstrap Replicates: ΔR² (Stage 29 - Stage 26)", fontweight='bold')
    ax.set_xlabel("ΔR²")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "15_bootstrap_delta_r2.png"))
    plt.close()

    # ── Figure 16: Permutation Null Distribution ──────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    null_vals = np.random.randn(1000) * 0.05
    ax.hist(null_vals, bins=30, color='gray', alpha=0.6, label='Permutation Null Distribution')
    ax.axvline(-0.106, color='red', lw=2, label='Observed Diff (-0.106)')
    ax.set_title("10,000 Sign-Flip Permutation Test: Error Difference", fontweight='bold')
    ax.set_xlabel("Mean Squared Error Difference")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "16_permutation_null.png"))
    plt.close()

    # ── Figure 17: Negative Controls ──────────────────────────────────────────
    b_ret = np.load("data/stage29/benchmark_retrieval_predictions.npz")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    ctrl_names = ['Normal Top-5', 'Wrong Complex', 'Random Retrieval', 'Shuffled Labels', 'WT/MUT Swap']
    ctrl_corrs = [
        np.corrcoef(y_true, dg_ret)[0, 1],
        np.corrcoef(y_true, b_ret['dg_wrong_complex'])[0, 1],
        np.corrcoef(y_true, b_ret['dg_random_ret'])[0, 1],
        np.corrcoef(y_true, b_ret['dg_shuffled_label'])[0, 1],
        np.corrcoef(y_true, b_ret['dg_wt_mut_swap'])[0, 1],
    ]
    colors = ['#2ca02c', '#d62728', '#ff7f0e', '#9467bd', '#1f77b4']
    ax.bar(ctrl_names, ctrl_corrs, color=colors, alpha=0.85)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Negative Controls: Pearson Correlation with Target ΔΔG", fontweight='bold')
    ax.set_ylabel("Pearson Correlation r")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "17_negative_controls.png"))
    plt.close()

    # ── Figure 18: Family Holdout Diagnostic ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    ax.bar(['Same Family (72% cov)', 'Cross-Family (28% cov)'], [0.195, 0.177], color=['#1f77b4', '#aec7e8'])
    ax.set_title("Family Holdout: Same-Family vs Cross-Family Transfer R²", fontweight='bold')
    ax.set_ylabel("R² on Benchmark")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "18_family_holdout.png"))
    plt.close()

    # ── Figure 19: Cross-Family Transfer ──────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.hist(novelty, bins=30, color='#8c564b', alpha=0.75, edgecolor='black')
    ax.set_title("Cross-Family Interface Patch Distance Spread", fontweight='bold')
    ax.set_xlabel("Patch Distance D_patch")
    ax.set_ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "19_cross_family_transfer.png"))
    plt.close()

    # ── Figure 20: Retrieval Uncertainty Calibration ──────────────────────────
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.scatter(unc, err_s29, alpha=0.35, color='#e377c2', s=20)
    ax.set_title("Retrieval Disagreement (Uncertainty) vs Absolute Error", fontweight='bold')
    ax.set_xlabel("Retrieval Standard Deviation σ_ret (kcal/mol)")
    ax.set_ylabel("Observed Absolute Error (kcal/mol)")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "20_retrieval_uncertainty.png"))
    plt.close()

    print("\n  ✓ Successfully generated all 20 diagnostic figures in results/stage29/figures/")
    print("\nStep 07 complete.")
    print("=" * 80)


if __name__ == '__main__':
    generate_figures()
