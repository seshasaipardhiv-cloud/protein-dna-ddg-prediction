"""
Stage 45 - Step 15: Publication Visualizations
Generates 10 figures in results/stage45/figures/:
  1. fig01_protein_dna_distribution.png
  2. fig02_residual_orthogonality_scatter.png
  3. fig03_beta_surface_oof.png
  4. fig04_reliability_manifold_distribution.png
  5. fig05_amplitude_saturation_curve.png
  6. fig06_component_correlation_heatmap.png
  7. fig07_placebo_control_breakdown.png
  8. fig08_bootstrap_ci_comparison.png
  9. fig09_loco_complex_improvement_distribution.png
 10. fig10_mechanism_stratification_performance.png
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set clean styling
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.titlesize": 14,
    "figure.autolayout": True,
})

def run_visualizations():
    print("=" * 70)
    print("STAGE 45 - STEP 15: GENERATE PUBLICATION VISUALIZATIONS")
    print("=" * 70)

    # 1. Figure 1: Protein vs DNA Mutation Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    categories = ["Training OOF (N=1630)", "Frozen Benchmark (N=976)"]
    prot_counts = [1180, 976]
    dna_counts = [450, 0]
    
    x = np.arange(len(categories))
    width = 0.4
    ax.bar(x - width/2, prot_counts, width, label="Protein Mutations (PDA Eligible)", color="#2b5c8f")
    ax.bar(x + width/2, dna_counts, width, label="DNA Mutations (Zero PDA Signal)", color="#d95f02")
    
    for i in range(len(categories)):
        ax.text(x[i] - width/2, prot_counts[i] + 20, str(prot_counts[i]), ha="center", fontweight="bold")
        if dna_counts[i] > 0:
            ax.text(x[i] + width/2, dna_counts[i] + 20, str(dna_counts[i]), ha="center", fontweight="bold")
        else:
            ax.text(x[i] + width/2, 20, "0", ha="center", fontweight="bold")
            
    ax.set_ylabel("Number of Mutations")
    ax.set_title("Stage 45: Strict Protein vs DNA Mutation Isolation")
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_ylim(0, 1300)
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig01_protein_dna_distribution.png")
    plt.close(fig)
    print("Saved fig01_protein_dna_distribution.png")

    # 2. Figure 2: Residual Orthogonality Scatter Plot
    res_data = np.load(OUTPUT_DIR / "stage45_oof_residuals.npz")
    c_pda = res_data["c_pda_5fold"]
    e41 = res_data["e41_oof"]
    is_prot = res_data["is_protein_oof"]

    fig, ax = plt.subplots(figsize=(6.5, 5), dpi=300)
    ax.scatter(c_pda[is_prot], e41[is_prot], color="#2b5c8f", alpha=0.35, s=25, edgecolors="none")
    # Trend line
    x_vals = np.linspace(np.min(c_pda[is_prot]), np.max(c_pda[is_prot]), 100)
    ax.plot(x_vals, 0.6118 * x_vals, color="#e41a1c", linewidth=2.5, label="OLS Slope = +0.6118 (r = +0.2851)")
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xlabel("Official PDA Correction c_PDA = y_PDA - y_Stage41")
    ax.set_ylabel("Stage 41 Residual e41 = y_true - y_Stage41")
    ax.set_title("Forensic Orthogonality: c_PDA vs Stage 41 Residual (N=1180)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig02_residual_orthogonality_scatter.png")
    plt.close(fig)
    print("Saved fig02_residual_orthogonality_scatter.png")

    # 3. Figure 3: Beta Surface on OOF Protein Data
    df_beta = pd.read_csv(OUTPUT_DIR / "stage45_beta_surface_oof.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)
    betas_curve = [-0.20, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50]
    # Compute delta SSE curve
    y_true_p = res_data["y_true_oof"][is_prot]
    y_s41_p = res_data["y_s41_oof"][is_prot]
    c_pda_p = c_pda[is_prot]
    base_sse_p = np.sum((y_true_p - y_s41_p) ** 2)
    dsse_curve = [np.sum((y_true_p - (y_s41_p + b * c_pda_p)) ** 2) - base_sse_p for b in betas_curve]

    ax.plot(betas_curve, dsse_curve, marker="o", color="#2b5c8f", linewidth=2, markersize=6)
    ax.axhline(0, color="black", linestyle="--", alpha=0.7)
    ax.axvline(0, color="black", linestyle="--", alpha=0.7)
    ax.axvline(0.20, color="#4daf4a", linestyle=":", label="Frozen Choice beta = +0.20 (Delta SSE = -69.67)")
    ax.scatter([-0.05], [np.sum((y_true_p - (y_s41_p - 0.05 * c_pda_p)) ** 2) - base_sse_p], color="#e41a1c", s=80, zorder=5, label="Stage 44 beta = -0.05 (+21.89 SSE on OOF!)")
    
    ax.set_xlabel("PDA Correction Multiplier (beta)")
    ax.set_ylabel("OOF Delta SSE vs Stage 41 (kcal/mol)²")
    ax.set_title("OOF Beta Surface: Robust Positive Gain vs Negative Inversion")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig03_beta_surface_oof.png")
    plt.close(fig)
    print("Saved fig03_beta_surface_oof.png")

    # 4. Figure 4: Reliability Distribution
    rel_data = np.load(OUTPUT_DIR / "stage45_reliability_scores.npz")
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    ax.hist(rel_data["r_oof_comp"], bins=25, alpha=0.6, color="#2b5c8f", label="Training OOF (mean=0.39)", density=True)
    ax.hist(rel_data["r_bm_comp"], bins=25, alpha=0.6, color="#4daf4a", label="Benchmark (mean=0.59)", density=True)
    ax.set_xlabel("Target-Free Composite Reliability R_PDA in [0, 1]")
    ax.set_ylabel("Probability Density")
    ax.set_title("Distribution of Target-Free Reliability Gate R_PDA")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig04_reliability_manifold_distribution.png")
    plt.close(fig)
    print("Saved fig04_reliability_manifold_distribution.png")

    # 5. Figure 5: Amplitude Saturation Curve
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    u_vals = np.linspace(0, 3.0, 150)
    amp_vals = u_vals / (1.0 + 0.7762 * u_vals)
    ax.plot(u_vals, amp_vals, color="#2b5c8f", linewidth=2.5, label="Saturating: u / (1 + 0.7762 u)")
    ax.plot(u_vals, u_vals, color="gray", linestyle="--", label="Linear Unbounded (u)")
    ax.set_xlabel("Raw Absolute Correction |c_PDA| (kcal/mol)")
    ax.set_ylabel("Damped Amplitude (kcal/mol)")
    ax.set_title("Model E: Bounded Amplitude Saturation Function")
    ax.legend(frameon=True)
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig05_amplitude_saturation_curve.png")
    plt.close(fig)
    print("Saved fig05_amplitude_saturation_curve.png")

    # 6. Figure 6: Component Correlation Heatmap
    df_corr = pd.read_csv(OUTPUT_DIR / "stage45_component_correlation.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    cax = ax.matshow(df_corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(cax)
    labels = [c.replace("_", " ") for c in df_corr.columns]
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="left")
    ax.set_yticklabels(labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = df_corr.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="black" if abs(val) < 0.6 else "white", fontsize=9)
    ax.set_title("OOF Component Residual Correlation Matrix", pad=25)
    fig.savefig(FIG_DIR / "fig06_component_correlation_heatmap.png")
    plt.close(fig)
    print("Saved fig06_component_correlation_heatmap.png")

    # 7. Figure 7: Placebo Control Breakdown
    df_placebos = pd.read_csv(OUTPUT_DIR / "stage45_placebos.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    y_pos = np.arange(len(df_placebos))
    bars = ax.barh(y_pos, df_placebos["delta_sse_vs_s41"], color=["#e41a1c" if s == "COLLAPSED" else "#2b5c8f" for s in df_placebos["status"]])
    ax.axvline(-38.4094, color="#4daf4a", linestyle="--", linewidth=2, label="Genuine Candidate (beta=0.10, Delta SSE = -38.41)")
    ax.axvline(0, color="black", linestyle="-", alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([c.replace("_", " ") for c in df_placebos["control_name"]])
    ax.invert_yaxis()
    ax.set_xlabel("Delta SSE vs Stage 41 (kcal/mol)²")
    ax.set_title("Placebo & Negative Controls: Complete Collapse of Gains")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig07_placebo_control_breakdown.png")
    plt.close(fig)
    print("Saved fig07_placebo_control_breakdown.png")

    # 8. Figure 8: Bootstrap CI Comparison
    with open(OUTPUT_DIR / "stage45_statistics.json") as f:
        stats = json.load(f)
    s_oof = stats["oof_learned_candidate_statistics"]
    s_s44 = stats["stage44_reference_candidate_statistics"]

    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=300)
    y_locs = [1, 0]
    points = [s_s44["delta_r2_point"], s_oof["delta_r2_point"]]
    cis = [s_s44["delta_r2_95ci"], s_oof["delta_r2_95ci"]]
    labels = ["Stage 44 Reference (beta=-0.05)", "OOF-Learned Candidate (beta=+0.20)"]

    for i in range(2):
        pt = points[i]
        ci = cis[i]
        ax.errorbar(pt, y_locs[i], xerr=[[pt - ci[0]], [ci[1] - pt]], fmt="o", color="#2b5c8f", elinewidth=2.5, capsize=6, markersize=7)
        ax.text(pt, y_locs[i] + 0.15, f"{pt:+.6f}\n95% CI: [{ci[0]:+.6f}, {ci[1]:+.6f}]", ha="center", fontsize=9)

    ax.axvline(0, color="#e41a1c", linestyle="--", linewidth=1.5, label="Null (Delta R² = 0)")
    ax.set_yticks(y_locs)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Benchmark Delta R² vs Stage 41")
    ax.set_title("Bootstrap 95% Confidence Intervals for Delta R²")
    ax.set_xlim(-0.045, 0.015)
    ax.legend(frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig08_bootstrap_ci_comparison.png")
    plt.close(fig)
    print("Saved fig08_bootstrap_ci_comparison.png")

    # 9. Figure 9: LOCO Complex Improvement Distribution
    fig, ax = plt.subplots(figsize=(6.5, 4.5), dpi=300)
    with open(OUTPUT_DIR / "stage45_loco_summary.json") as f:
        loco_data = json.load(f)
    counts = [loco_data["improved_complexes"], loco_data["degraded_complexes"]]
    labels = [f"Improved ({loco_data['improved_complexes']})", f"Degraded ({loco_data['degraded_complexes']})"]
    colors = ["#4daf4a", "#e41a1c"]
    ax.bar(labels, counts, color=colors, width=0.5)
    ax.set_ylabel("Number of Complexes")
    ax.set_title(f"LOCO Cross-Validation: {loco_data['pct_improved']:.1f}% Complexes Improved (N=258)")
    for i, c in enumerate(counts):
        ax.text(i, c + 3, f"{c} ({c/258*100:.1f}%)", ha="center", fontweight="bold")
    ax.set_ylim(0, 210)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig09_loco_complex_improvement_distribution.png")
    plt.close(fig)
    print("Saved fig09_loco_complex_improvement_distribution.png")

    # 10. Figure 10: Mechanism Stratification
    df_strat = pd.read_csv(OUTPUT_DIR / "stage45_stratification.csv")
    df_mech = df_strat[df_strat["stratification"] == "mechanism"].sort_values(by="delta_sse")
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    y_pos = np.arange(len(df_mech))
    ax.barh(y_pos, df_mech["delta_sse"], color=["#4daf4a" if x < 0 else "#e41a1c" for x in df_mech["delta_sse"]])
    ax.axvline(0, color="black", linestyle="-")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([s.replace("_", " ") for s in df_mech["subgroup"]])
    ax.set_xlabel("Benchmark Delta SSE vs Stage 41 (kcal/mol)²")
    ax.set_title("Benchmark Stratification by Mutation Mechanism")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    fig.savefig(FIG_DIR / "fig10_mechanism_stratification_performance.png")
    plt.close(fig)
    print("Saved fig10_mechanism_stratification_performance.png")

    print("\nAll 10 publication figures generated successfully in results/stage45/figures/.")

if __name__ == "__main__":
    run_visualizations()
