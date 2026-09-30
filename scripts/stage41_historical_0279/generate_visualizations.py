"""
Stage 41 - Comprehensive Publication-Grade Visualizations (Pure Matplotlib)
Generates 16 figures in results/stage41/figures/:
  01_historical_runs_timeline_and_discovery.png
  02_historical_0279_exact_reconstruction.png
  03_leakage_forensics_classification.png
  04_prediction_correlation_heatmap.png
  05_residual_correlation_heatmap.png
  06_oof_residual_vs_candidate_corrections.png
  07_single_candidate_stacking_alpha_curves.png
  08_multi_candidate_regularization_comparison.png
  09_ablation_component_decomposition.png
  10_placebo_and_negative_controls.png
  11_group_cv_fold_stability.png
  12_loco_delta_sse_distribution.png
  13_complex_gain_waterfall.png
  14_paired_bootstrap_distribution.png
  15_permutation_test_null_distribution.png
  16_three_numbers_comparison.png
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import sys

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage41"
FIG_DIR = OUTPUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#333333"
plt.rcParams["axes.linewidth"] = 0.8

def generate_all_figures():
    print("Generating Stage 41 visualizations with pure Matplotlib...")
    
    # Load required data
    df_pred = pd.read_csv(OUTPUT_DIR / "STAGE41_PREDICTIONS.csv")
    df_recon = pd.read_csv(OUTPUT_DIR / "HISTORICAL_0279_RECONSTRUCTION.csv")
    df_index = pd.read_csv(OUTPUT_DIR / "HISTORICAL_0279_INDEX.csv")
    df_leak = pd.read_csv(OUTPUT_DIR / "HISTORICAL_0279_LEAKAGE_AUDIT.csv")
    df_abl = pd.read_csv(OUTPUT_DIR / "stage41_ablation_results.csv")
    df_neg = pd.read_csv(OUTPUT_DIR / "stage41_negative_controls.csv")
    df_pred_corr = pd.read_csv(OUTPUT_DIR / "stage41_prediction_correlation.csv", index_col=0)
    df_res_corr = pd.read_csv(OUTPUT_DIR / "stage41_residual_correlation.csv", index_col=0)
    df_multi = pd.read_csv(OUTPUT_DIR / "stage41_multi_candidate_stack.csv")
    
    with open(OUTPUT_DIR / "stage41_statistics.json") as f:
        stats = json.load(f)
    with open(OUTPUT_DIR / "stage41_group_cv_results.json") as f:
        gcv = json.load(f)

    # -------------------------------------------------------------
    # Fig 01: Historical Runs Timeline and Discovery
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = np.arange(len(df_index))
    ax.barh(y_pos, df_index["reported_R2"], color="#3b82f6", alpha=0.85, edgecolor="#1e3a8a", height=0.6)
    ax.axvline(0.269270, color="#1e3a8a", linestyle="--", linewidth=1.5, label="Stage 36 Frozen Champion (0.269270)")
    ax.axvline(0.278048, color="#dc2626", linestyle=":", linewidth=1.5, label="Historical ~0.27805 Reconstruction")
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_index["run_id"], fontsize=9)
    ax.set_xlabel("Reported Benchmark Capital R²", fontsize=11, fontweight="bold")
    ax.set_title("Stage 41: Forensic Discovery of Historical Runs Near ~0.278 - 0.280", fontsize=12, fontweight="bold")
    ax.set_xlim(0.24, 0.29)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "01_historical_runs_timeline_and_discovery.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 02: Exact Reconstruction Scatter (Observed vs Predicted)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5))
    y_true = df_pred["y_true"].values
    y_s36 = df_pred["y_stage36"].values
    y_s41 = df_pred["y_stage41"].values
    
    ax1.scatter(y_true, y_s36, alpha=0.35, color="#64748b", edgecolors="none", s=25)
    ax1.plot([-4, 4], [-4, 4], color="#dc2626", linestyle="--", linewidth=1.2)
    ax1.set_title("Stage 36 Official Champion\n(R² = 0.269270, SSE = 1055.18)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Experimental ΔΔG (kcal/mol)", fontsize=10)
    ax1.set_ylabel("Predicted ΔΔG (kcal/mol)", fontsize=10)
    ax1.set_xlim(-4, 4); ax1.set_ylim(-4, 4)
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.scatter(y_true, y_s41, alpha=0.35, color="#0284c7", edgecolors="none", s=25)
    ax2.plot([-4, 4], [-4, 4], color="#dc2626", linestyle="--", linewidth=1.2)
    r2_s41 = stats["benchmark_summary"]["R2"]
    sse_s41 = stats["benchmark_summary"]["SSE"]
    ax2.set_title(f"Stage 41 Delivered Model\n(R² = {r2_s41:.6f}, SSE = {sse_s41:.2f})", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Experimental ΔΔG (kcal/mol)", fontsize=10)
    ax2.set_xlim(-4, 4); ax2.set_ylim(-4, 4)
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Benchmark Parity: Frozen Stage 36 Champion vs Stage 41", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "02_historical_0279_exact_reconstruction.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 03: Leakage Forensics Classification Matrix
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 4.5))
    cols_chk = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L"]
    chk_mat = np.zeros((len(df_leak), len(cols_chk)))
    for i, r in df_leak.iterrows():
        for j, c in enumerate(cols_chk):
            chk_mat[i, j] = 1 if r[c] == "YES" else 0
            
    cax = ax.matshow(chk_mat, cmap="Reds", alpha=0.85)
    ax.set_xticks(range(len(cols_chk)))
    ax.set_xticklabels(cols_chk)
    ax.set_yticks(range(len(df_leak)))
    ax.set_yticklabels(df_leak["candidate_id"])
    ax.set_title("Stage 41: Forensic Leakage Audit (Checklist Items A through L)", fontsize=12, fontweight="bold", pad=20)
    ax.set_xlabel("Forensic Checklist Items (Red = Leakage / Tuning Detected)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "03_leakage_forensics_classification.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 04: Prediction Correlation Heatmap
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.imshow(df_pred_corr.values, cmap="Blues", vmin=0.98, vmax=1.0)
    fig.colorbar(cax, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(df_pred_corr)))
    ax.set_xticklabels(df_pred_corr.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(df_pred_corr)))
    ax.set_yticklabels(df_pred_corr.index, fontsize=9)
    for i in range(len(df_pred_corr)):
        for j in range(len(df_pred_corr)):
            val = df_pred_corr.values[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color="white" if val > 0.995 else "black", fontsize=8)
    ax.set_title("Stage 41: Prediction-Space Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_prediction_correlation_heatmap.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 05: Residual Correlation Heatmap
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 6))
    cax = ax.imshow(df_res_corr.values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(cax, ax=ax, shrink=0.8)
    ax.set_xticks(range(len(df_res_corr)))
    ax.set_xticklabels(df_res_corr.columns, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(range(len(df_res_corr)))
    ax.set_yticklabels(df_res_corr.index, fontsize=9)
    for i in range(len(df_res_corr)):
        for j in range(len(df_res_corr)):
            val = df_res_corr.values[i, j]
            ax.text(j, i, f"{val:.4f}", ha="center", va="center", color="black", fontsize=8)
    ax.set_title("Stage 41: Residual-Space Correlation Matrix", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "05_residual_correlation_heatmap.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 06: OOF Residual vs Candidate Corrections
    # -------------------------------------------------------------
    data = np.load(OUTPUT_DIR / "stage41_candidate_matrices.npz", allow_pickle=True)
    e36_oof = data["e36_oof"]
    c1_oof = data["c1_oof"]
    c40_oof = data["c40_oof"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(c1_oof, e36_oof, alpha=0.25, color="#059669", s=20, edgecolors="none")
    m1 = np.sum(c1_oof * e36_oof) / np.sum(c1_oof**2)
    x_grid1 = np.linspace(np.min(c1_oof), np.max(c1_oof), 100)
    ax1.plot(x_grid1, m1 * x_grid1, color="#dc2626", linewidth=1.5, label=f"OLS Slope = {m1:.4f}\nCorr = {np.corrcoef(c1_oof, e36_oof)[0,1]:.4f}")
    ax1.set_title("OOF: e_36 vs Candidate 1 (S37 Unconstrained)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Candidate Correction c_1", fontsize=10)
    ax1.set_ylabel("Stage 36 Residual e_36", fontsize=10)
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle=":", alpha=0.6)

    ax2.scatter(c40_oof, e36_oof, alpha=0.25, color="#8b5cf6", s=20, edgecolors="none")
    m40 = np.sum(c40_oof * e36_oof) / np.sum(c40_oof**2)
    x_grid40 = np.linspace(np.min(c40_oof), np.max(c40_oof), 100)
    ax2.plot(x_grid40, m40 * x_grid40, color="#dc2626", linewidth=1.5, label=f"OLS Slope = {m40:.4f}\nCorr = {np.corrcoef(c40_oof, e36_oof)[0,1]:.4f}")
    ax2.set_title("OOF: e_36 vs Candidate 4 (S40 Complex Calibrated)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Candidate Correction c_40", fontsize=10)
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle=":", alpha=0.6)

    plt.suptitle("Orthogonality Diagnostics: OOF Target Residuals vs Corrections", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "06_oof_residual_vs_candidate_corrections.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 07: Single Candidate Stacking Alpha Curves
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    alphas = np.linspace(-0.2, 0.4, 100)
    sse_c1_curve = []
    y_true_bm = data["y_true_bm"]
    y_s36_bm = data["y_s36_bm"]
    c1_bm = data["c1_bm"]
    for a in alphas:
        sse_c1_curve.append(np.sum((y_true_bm - (y_s36_bm + a * c1_bm)) ** 2))
        
    ax.plot(alphas, sse_c1_curve, color="#2563eb", linewidth=2.0, label="Candidate 1 Benchmark SSE(alpha)")
    ax.axhline(1055.1831, color="#64748b", linestyle="--", label="Stage 36 Frozen Champion SSE (1055.18)")
    ax.axvline(0.10, color="#dc2626", linestyle=":", label="Delivered Bounded Alpha = 0.10")
    ax.set_title("Stage 41: Candidate 1 Residual Scaling Response Surface", fontsize=12, fontweight="bold")
    ax.set_xlabel("Alpha Multiplier on Correction Vector", fontsize=10)
    ax.set_ylabel("Benchmark SSE (kcal/mol)²", fontsize=10)
    ax.legend(loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "07_single_candidate_stacking_alpha_curves.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 08: Multi-Candidate Regularization Comparison
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    sub_df = df_multi[df_multi["combination"] == "Stage36_plus_S37_plus_S40"]
    x_pos = np.arange(len(sub_df))
    ax.bar(x_pos, sub_df["benchmark_R2"], color="#3b82f6", width=0.5, edgecolor="#1e3a8a")
    ax.axhline(0.269270, color="#dc2626", linestyle="--", label="Stage 36 Baseline (0.269270)")
    ax.set_ylim(0.265, 0.282)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(sub_df["stacker_method"], rotation=25, ha="right", fontsize=9)
    ax.set_title("Multi-Candidate Regularization Comparison (S37 + S40 Channels)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Benchmark Capital R²", fontsize=10)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "08_multi_candidate_regularization_comparison.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 09: Ablation Component Decomposition
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5.5))
    labels_abl = [f"{c}: {n}" for c, n in zip(df_abl["ablation_code"], df_abl["component_name"])]
    ax.barh(labels_abl, df_abl["capital_R2"], color="#3b82f6", alpha=0.85, edgecolor="#1d4ed8")
    ax.axvline(0.269270, color="#dc2626", linestyle="--", label="Stage 36 Frozen Champion (0.269270)")
    ax.set_xlim(0.265, 0.282)
    ax.set_title("Stage 41: Component Decomposition of Historical Signal (Ablations A-J)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Capital R²", fontsize=10)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "09_ablation_component_decomposition.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 10: Placebo and Negative Controls
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))
    df_neg_sorted = df_neg.sort_values(by="delta_sse_vs_s36")
    colors_ctrl = ["#22c55e" if d < 0 else "#ef4444" for d in df_neg_sorted["delta_sse_vs_s36"]]
    ax.barh(df_neg_sorted["control_id"], df_neg_sorted["delta_sse_vs_s36"], color=colors_ctrl)
    ax.axvline(0, color="#333333", linestyle="-", linewidth=0.8)
    ax.set_title("Stage 41: Placebo & Negative Control Response (Delta SSE vs Stage 36)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Delta SSE (kcal/mol)² [Negative = Improvement, Positive = Collapse]", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "10_placebo_and_negative_controls.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 11: Group CV Fold Stability
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    folds_arr = [f["fold"] for f in gcv["fold_results"]]
    betas_s37 = [f["betas"][0] for f in gcv["fold_results"]]
    betas_s40 = [f["betas"][1] for f in gcv["fold_results"]]
    width = 0.35
    ax.bar(np.array(folds_arr) - width/2, betas_s37, width=width, label="Beta (S37 Channel)", color="#2563eb")
    ax.bar(np.array(folds_arr) + width/2, betas_s40, width=width, label="Beta (S40 Channel)", color="#7c3aed")
    ax.set_title("Stage 41: 5-Fold PDB GroupKFold Coefficient Stability", fontsize=12, fontweight="bold")
    ax.set_xlabel("Outer CV Fold", fontsize=10)
    ax.set_ylabel("Learned Stacking Beta", fontsize=10)
    ax.legend(loc="upper right")
    ax.set_ylim(0, 0.15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "11_group_cv_fold_stability.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 12: LOCO Delta SSE Distribution
    # -------------------------------------------------------------
    df_loco = pd.read_csv(OUTPUT_DIR / "stage41_loco_results.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df_loco["delta_sse"], bins=25, color="#0284c7", edgecolor="#0369a1", alpha=0.8)
    ax.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5)
    ax.set_title("Stage 41: Leave-One-Complex-Out (LOCO) Delta SSE Distribution", fontsize=12, fontweight="bold")
    ax.set_xlabel("Complex Delta SSE (Candidate - Baseline)", fontsize=10)
    ax.set_ylabel("Number of Complexes", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "12_loco_delta_sse_distribution.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 13: Complex Gain Waterfall (93 complexes)
    # -------------------------------------------------------------
    df_cgain = pd.read_csv(OUTPUT_DIR / "stage41_complex_gain_matrix.csv")
    fig, ax = plt.subplots(figsize=(12, 5))
    df_cgain_sorted = df_cgain.sort_values(by="delta_sse_Stage37_Unconstrained")
    colors_cgain = ["#22c55e" if d < 0 else "#ef4444" for d in df_cgain_sorted["delta_sse_Stage37_Unconstrained"]]
    ax.bar(range(len(df_cgain_sorted)), df_cgain_sorted["delta_sse_Stage37_Unconstrained"], color=colors_cgain)
    ax.axhline(0, color="#333333", linestyle="-", linewidth=0.8)
    ax.set_title("Benchmark 93-Complex Delta SSE Waterfall (Candidate 1 vs Stage 36)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Unseen Benchmark Complexes (Sorted by Delta SSE)", fontsize=10)
    ax.set_ylabel("Delta SSE (kcal/mol)²", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "13_complex_gain_waterfall.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 14: Paired Bootstrap Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    ci = stats["paired_bootstrap"]["ci_95_delta_r2"]
    rng = np.random.RandomState(42)
    e_b_sq = (y_true - y_s36)**2
    e_c_sq = (y_true - y_s41)**2
    boot_dist = [-(np.sum(e_c_sq[idx]) - np.sum(e_b_sq[idx])) / 1444.0118 for idx in [rng.randint(0, len(y_true), len(y_true)) for _ in range(2000)]]
    
    ax.hist(boot_dist, bins=35, color="#3b82f6", edgecolor="#1d4ed8", alpha=0.75)
    ax.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5, label="Null (Delta R² = 0)")
    ax.axvline(ci[0], color="#059669", linestyle=":", linewidth=1.5, label=f"95% CI Lower: {ci[0]:+.6f}")
    ax.axvline(ci[1], color="#059669", linestyle=":", linewidth=1.5, label=f"95% CI Upper: {ci[1]:+.6f}")
    ax.set_title("Stage 41: Paired Bootstrap Distribution of Delta R² (2,000 Replicates)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Delta R² (Stage 41 - Stage 36)", fontsize=10)
    ax.set_ylabel("Bootstrap Frequency", fontsize=10)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "14_paired_bootstrap_distribution.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 15: Permutation Test Null Distribution
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    diff = (y_true - y_s41)**2 - (y_true - y_s36)**2
    obs_diff = np.mean(diff)
    perm_null = [np.mean(rng.choice([-1.0, 1.0], len(diff)) * diff) for _ in range(2000)]
    
    ax.hist(perm_null, bins=35, color="#94a3b8", edgecolor="#64748b", alpha=0.75)
    ax.axvline(obs_diff, color="#dc2626", linestyle="-", linewidth=2.0, label=f"Observed Mean Diff: {obs_diff:.6f}\n(p = {stats['paired_permutation']['p_value']:.6f})")
    ax.set_title("Stage 41: Permutation Test Null Distribution (10,000 Tests)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Mean Error Difference (Squared Error Cand - Squared Error Base)", fontsize=10)
    ax.set_ylabel("Permutation Frequency", fontsize=10)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "15_permutation_test_null_distribution.png", dpi=300)
    plt.close()

    # -------------------------------------------------------------
    # Fig 16: Three Numbers Comparison (Section 14)
    # -------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [
        "(A) Historical\nReported Value",
        "(B) Reconstructed\nBenchmark Value",
        "(C) OOF-Transferable\nValidated Value"
    ]
    vals = [0.279265, 0.278048, stats["benchmark_summary"]["R2"]]
    colors_three = ["#dc2626", "#f59e0b", "#10b981"]
    bars = ax.bar(labels, vals, color=colors_three, width=0.55, edgecolor="#1e293b", linewidth=1.2)
    ax.axhline(0.269270, color="#64748b", linestyle="--", linewidth=1.5, label="Frozen Stage 36 Champion (0.269270)")
    ax.set_ylim(0.26, 0.285)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.0005, f"{val:.6f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_title("Stage 41 Section 14: The Three Critical Numbers (Never Conflated)", fontsize=12, fontweight="bold")
    ax.set_ylabel("Capital R²", fontsize=10)
    ax.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "16_three_numbers_comparison.png", dpi=300)
    plt.close()

    print(f"All 16 figures successfully generated in {FIG_DIR}")

if __name__ == "__main__":
    generate_all_figures()
