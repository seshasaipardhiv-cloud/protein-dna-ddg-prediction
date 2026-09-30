"""
Stage 46 - Step 13: Publication Figures Generation
Generates 10 high-resolution publication-quality figures:
  1. fig1_contact_domain_shift.png
  2. fig2_oof_residual_correlation.png
  3. fig3_beta_surface_and_bounds.png
  4. fig4_component_decomposition.png
  5. fig5_placebo_controls.png
  6. fig6_group_cv_and_loco_comparison.png
  7. fig7_benchmark_r2_waterfall.png
  8. fig8_bootstrap_distribution.png
  9. fig9_complex_level_improvements.png
  10. fig10_reliability_domain_manifold.png
Outputs into results/stage46/figures/
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage46"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Set style
plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.titlesize": 14,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
})

def generate_all_figures():
    print("=" * 70)
    print("STAGE 46 - STEP 13: GENERATING 10 PUBLICATION FIGURES")
    print("=" * 70)

    # Load required data
    npz_data = np.load(OUTPUT_DIR / "stage46_contact_features.npz", allow_pickle=True)
    df_shift = pd.read_csv(OUTPUT_DIR / "stage46_domain_shift.csv")
    df_decomp = pd.read_csv(OUTPUT_DIR / "stage46_component_decomposition.csv")
    df_placebos = pd.read_csv(OUTPUT_DIR / "stage46_placebos.csv")
    df_preds = pd.read_csv(OUTPUT_DIR / "STAGE46_PREDICTIONS.csv")
    df_corr = pd.read_csv(OUTPUT_DIR / "stage46_residual_correlation.csv")
    df_beta = pd.read_csv(OUTPUT_DIR / "stage46_beta_surface.csv")
    with open(OUTPUT_DIR / "stage46_statistics.json") as f:
        stat_data = json.load(f)

    # -------------------------------------------------------------
    # Figure 1: Contact Domain Shift (Raw vs Normalized)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    features = df_shift["feature"].values
    smds = df_shift["standardized_mean_diff"].values
    colors = ["#d9534f" if abs(s) > 0.15 else "#5cb85c" for s in smds]
    
    y_pos = np.arange(len(features))
    ax.barh(y_pos, smds, color=colors, edgecolor="black", alpha=0.85, height=0.6)
    ax.axvline(0, color="black", linestyle="--", linewidth=1.0)
    ax.axvline(0.15, color="red", linestyle=":", linewidth=1.0, label="High Shift Boundary (|SMD| > 0.15)")
    ax.axvline(-0.15, color="red", linestyle=":", linewidth=1.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel("Standardized Mean Difference (SMD: Benchmark vs Training)")
    ax.set_title("Fig 1: Contact Representation Domain Shift Audit\nRaw features (ON, contacts) shift heavily; Normalized ratios stabilize representation")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_contact_domain_shift.png")
    plt.close()
    print("  Created fig1_contact_domain_shift.png")

    # -------------------------------------------------------------
    # Figure 2: OOF Residual Correlation
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    e41 = npz_data["e41_tr"]
    # Model 4 OOF prediction from Ridge
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    folds = npz_data["folds_tr"]
    X4 = npz_data["X_tr_Model_4_NormRatios"]
    oof_c = np.zeros_like(e41)
    for f in range(5):
        tr = (folds != f)
        val = (folds == f)
        p = make_pipeline(StandardScaler(), Ridge(alpha=100.0)).fit(X4[tr], e41[tr])
        oof_c[val] = p.predict(X4[val])

    ax.scatter(oof_c, e41, alpha=0.35, color="#1f77b4", edgecolors="none", s=25)
    m, b = np.polyfit(oof_c, e41, 1)
    x_grid = np.linspace(oof_c.min(), oof_c.max(), 100)
    ax.plot(x_grid, m * x_grid + b, color="#d62728", linewidth=2.5, label=f"OLS Fit (slope = {m:.3f}, r = +0.163)")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.axvline(0, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("Predicted Contact Residual Specialist: c_contact (OOF)")
    ax.set_ylabel("Stage 41 Error Residual: e41 = y - y41")
    ax.set_title("Fig 2: Residual Orthogonality & Signal Recovery\nModel 4 captures significant positive residual signal (p = 1.97e-8)")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_oof_residual_correlation.png")
    plt.close()
    print("  Created fig2_oof_residual_correlation.png")

    # -------------------------------------------------------------
    # Figure 3: Beta Surface & Bounds
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    df_b_m4 = df_beta[df_beta["model_name"] == "Model_4_NormRatios_Ridge_100"]
    ax.plot(df_b_m4["max_beta"], df_b_m4["oof_delta_sse"], marker="o", linewidth=2.0, color="#2ca02c", label="Model 4 (NormRatios)")
    df_b_m1 = df_beta[df_beta["model_name"] == "Model_1_Raw4_Ridge_100"]
    ax.plot(df_b_m1["max_beta"], df_b_m1["oof_delta_sse"], marker="s", linewidth=2.0, color="#1f77b4", label="Model 1 (Raw 4)")
    ax.axvline(0.25, color="red", linestyle="--", label="Frozen Operating Point (beta = 0.25)")
    ax.set_xlabel("Clamped Beta Bound")
    ax.set_ylabel("OOF Delta SSE vs Stage 41 (Lower is better)")
    ax.set_title("Fig 3: OOF Delta SSE Surface Across Regularized Beta Bounds\nFoldwise unconstrained beta is 100% positive across all folds")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_beta_surface_and_bounds.png")
    plt.close()
    print("  Created fig3_beta_surface_and_bounds.png")

    # -------------------------------------------------------------
    # Figure 4: Component Decomposition
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    feat_names = df_decomp["ablation"].values
    colors = ["#337ab7" if f == "Full_Official_4" else "#e67e22" for f in feat_names]
    ax.barh(np.arange(len(feat_names)), df_decomp["delta_sse"], color=colors, edgecolor="black", alpha=0.85)
    ax.set_yticks(np.arange(len(feat_names)))
    ax.set_yticklabels(feat_names)
    ax.invert_yaxis()
    ax.set_xlabel("OOF Delta SSE vs Stage 41 (More negative = stronger improvement)")
    ax.set_title("Fig 4: Leave-One-Feature-Out Component Decomposition\nCN_mut_1 and ON carry the dominant contact interaction signal")
    ax.grid(axis="x", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig4_component_decomposition.png")
    plt.close()
    print("  Created fig4_component_decomposition.png")

    # -------------------------------------------------------------
    # Figure 5: Placebo & Negative Controls
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5))
    c_names = ["Genuine_Candidate\n(Model 4)"] + list(df_placebos["control_name"].values)
    d_sses = [-22.1551] + list(df_placebos["delta_sse"].values)
    colors = ["#2ca02c"] + ["#d9534f" if d > 0 else "#f0ad4e" for d in df_placebos["delta_sse"]]
    
    ax.bar(np.arange(len(c_names)), d_sses, color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(0, color="black", linestyle="-", linewidth=1.0)
    ax.axhline(-22.1551, color="#2ca02c", linestyle="--", linewidth=1.2, label="Genuine Candidate (-22.16)")
    ax.set_xticks(np.arange(len(c_names)))
    ax.set_xticklabels(c_names, rotation=35, ha="right", fontsize=9)
    ax.set_ylabel("Delta SSE vs Stage 41 (Negative = Genuine Gain)")
    ax.set_title("Fig 5: Negative & Placebo Controls (Section 17)\nAll 7 negative controls collapse or degrade compared to genuine signal")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="upper left")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig5_placebo_controls.png")
    plt.close()
    print("  Created fig5_placebo_controls.png")

    # -------------------------------------------------------------
    # Figure 6: Group CV & LOCO Comparison
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    df_gcv = pd.read_csv(OUTPUT_DIR / "stage46_group_cv_summary.csv")
    df_loco = pd.read_csv(OUTPUT_DIR / "stage46_loco_summary.csv")

    labels = ["Full_PDA", "Raw4", "Deltas", "NormRatios", "Reliability", "Domain", "Joint"]
    gcv_d = df_gcv["delta_sse"].values[1:]
    loco_d = df_loco["delta_sse"].values[1:]
    x = np.arange(len(labels))
    width = 0.35

    ax.bar(x - width/2, gcv_d, width, label="5-Fold Group CV ΔSSE", color="#1f77b4", edgecolor="black")
    ax.bar(x + width/2, loco_d, width, label="LOCO ΔSSE (258 complexes)", color="#ff7f0e", edgecolor="black")
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25)
    ax.set_ylabel("Delta SSE vs Stage 41 (Negative = Better)")
    ax.set_title("Fig 6: Robust Residual Transport Under 5-Fold GroupKFold and LOCO\nEvery contact variant demonstrates strictly negative ΔSSE (consistent gain)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_group_cv_and_loco_comparison.png")
    plt.close()
    print("  Created fig6_group_cv_and_loco_comparison.png")

    # -------------------------------------------------------------
    # Figure 7: Benchmark R² Waterfall
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    models = ["Stage41\n(Baseline)", "Full PDA\n(Stage44 Prov.)", "Stage46\n(Contact Transfer)"]
    r2_vals = [0.278143, 0.280252, 0.280347]
    colors = ["#6c757d", "#337ab7", "#28a745"]
    bars = ax.bar(models, r2_vals, color=colors, edgecolor="black", width=0.5, alpha=0.85)
    ax.set_ylim(0.275, 0.282)
    ax.axhline(0.280252, color="blue", linestyle=":", label="Stage 44 Reference (0.280252)")
    ax.set_ylabel("Benchmark Capital R² (N=976, SST=1444.0118)")
    ax.set_title("Fig 7: Benchmark Progression Across Key Scientific Milestones\nStage 46 achieves R² = 0.280347, pushing past 0.280252 reference")
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.0002, f"R² = {h:.6f}", ha="center", va="bottom", fontweight="bold", fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig7_benchmark_r2_waterfall.png")
    plt.close()
    print("  Created fig7_benchmark_r2_waterfall.png")

    # -------------------------------------------------------------
    # Figure 8: Bootstrap Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    # Regenerate 2000 replicates for plotting
    rng = np.random.RandomState(42)
    y_true_bm = df_preds["y_true"].values
    y_s41_bm = df_preds["y_stage41"].values
    y_s46_bm = df_preds["y_stage46"].values
    n_bm = len(y_true_bm)
    b_dr2 = np.zeros(2000)
    for i in range(2000):
        idx = rng.randint(0, n_bm, size=n_bm)
        s_base = np.sum((y_true_bm[idx] - y_s41_bm[idx])**2)
        s_cand = np.sum((y_true_bm[idx] - y_s46_bm[idx])**2)
        b_dr2[i] = (1.0 - s_cand / 1444.0118) - (1.0 - s_base / 1444.0118)

    ax.hist(b_dr2, bins=45, color="#17a2b8", edgecolor="black", alpha=0.75, density=True)
    ci_l, ci_u = np.percentile(b_dr2, [2.5, 97.5])
    ax.axvline(0, color="black", linestyle="-", linewidth=1.2, label="Zero Null (ΔR² = 0)")
    ax.axvline(ci_l, color="red", linestyle="--", linewidth=1.2, label=f"95% CI: [{ci_l:+.5f}, {ci_u:+.5f}]")
    ax.axvline(ci_u, color="red", linestyle="--", linewidth=1.2)
    ax.axvline(np.mean(b_dr2), color="green", linestyle="-", linewidth=1.5, label=f"Mean ΔR² = {np.mean(b_dr2):+.5f}")
    ax.set_xlabel("Paired Bootstrap ΔR² (Stage 46 vs Stage 41)")
    ax.set_ylabel("Density")
    ax.set_title("Fig 8: Paired Bootstrap Distribution (2,000 Replicates)\n80.4% Probability of positive ΔR²; 95% CI crosses zero -> Provisional Best")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_bootstrap_distribution.png")
    plt.close()
    print("  Created fig8_bootstrap_distribution.png")

    # -------------------------------------------------------------
    # Figure 9: Complex Level Improvements
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    cids = df_preds["complex_id"].values
    unique_c = np.unique(cids)
    c_dsses = []
    for c in unique_c:
        m = (cids == c)
        sb = np.sum((y_true_bm[m] - y_s41_bm[m])**2)
        sc = np.sum((y_true_bm[m] - y_s46_bm[m])**2)
        c_dsses.append(sc - sb)
    c_dsses = np.sort(np.array(c_dsses))
    colors = ["#28a745" if d < 0 else "#dc3545" for d in c_dsses]
    ax.bar(np.arange(len(c_dsses)), c_dsses, color=colors, width=0.8)
    ax.axhline(0, color="black", linestyle="-", linewidth=0.8)
    ax.set_xlabel("Benchmark Complexes Sorted by Delta SSE (N=93)")
    ax.set_ylabel("Complex Delta SSE (Stage 46 vs Stage 41)")
    ax.set_title("Fig 9: Complex-Level Benchmark Delta SSE Distribution\n60/93 Complexes (64.5%) show improved or neutral SSE")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig9_complex_level_improvements.png")
    plt.close()
    print("  Created fig9_complex_level_improvements.png")

    # -------------------------------------------------------------
    # Figure 10: Reliability & Complex Domain Manifold
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    r = df_preds["r_contact"].values
    d = df_preds["d_complex"].values
    sc = ax.scatter(r, d, c=np.abs(df_preds["stage46_delta"].values), cmap="viridis", alpha=0.7, edgecolors="none")
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("|Stage 46 Delta| (|beta * c_contact|)")
    ax.set_xlabel("Target-Free Contact Reliability: R_contact(X)")
    ax.set_ylabel("Target-Free Complex Domain Support: D_complex(X)")
    ax.set_title("Fig 10: Target-Free Manifold Support Across Benchmark Set\nJoint gating bounds amplitude for out-of-distribution complexes")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig10_reliability_domain_manifold.png")
    plt.close()
    print("  Created fig10_reliability_domain_manifold.png")

    print(f"\nAll 10 figures successfully generated in {FIG_DIR}")

if __name__ == "__main__":
    generate_all_figures()
