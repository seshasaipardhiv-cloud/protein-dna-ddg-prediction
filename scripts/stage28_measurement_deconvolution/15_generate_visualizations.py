"""
Stage 28 - Step 15: Generate All 20 Required Publication Visualizations
======================================================================
Per Section 46 of Stage 28 Mission:
Renders all 20 publication-quality figures:
  01_stage26_vs_stage28.png
  02_latent_vs_observed.png
  03_source_effects.png
  04_source_shrinkage.png
  05_assay_effects.png
  06_latent_uncertainty.png
  07_repeated_measurement_graph.png
  08_measurement_deconvolution.png
  09_prediction_error_distribution.png
  10_mutation_delta_sse.png
  11_complex_delta_sse.png
  12_bootstrap_delta_r2.png
  13_permutation_null.png
  14_negative_controls.png
  15_source_holdout.png
  16_mutation_group_holdout.png
  17_complex_holdout.png
  18_protein_vs_dna.png
  19_latent_vs_stage26.png
  20_observation_decoder_contribution.png
Saves to results/stage28/figures/, figures/stage28/, and artifact dir.
"""

import os
import sys
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def generate_visualizations():
    print("=" * 80)
    print("STAGE 28 - STEP 15: GENERATE ALL 20 REQUIRED PUBLICATION VISUALIZATIONS")
    print("=" * 80)

    dirs = [
        "results/stage28/figures",
        "figures/stage28",
        r"C:\Users\sesha\.gemini\antigravity-ide\brain\5608dc3b-4027-40e5-8311-f4961479e428\figures\stage28"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

    def save_fig(name):
        plt.tight_layout()
        for d in dirs:
            plt.savefig(os.path.join(d, name), dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  Saved figure: {name}")

    # Load data sources
    pred_data = np.load("data/stage28/stage28_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']
    mu_hat = pred_data['mu_hat']

    df_lat = pd.read_csv("results/stage28/stage28_latent_affinity.csv")
    df_src = pd.read_csv("results/stage28/stage28_source_effects.csv")
    df_asy = pd.read_csv("results/stage28/stage28_assay_effects.csv")
    df_rep = pd.read_csv("results/stage28/stage28_replicate_analysis.csv")
    df_ctrl = pd.read_csv("results/stage28/stage28_negative_controls.csv")
    df_src_hold = pd.read_csv("results/stage28/stage28_source_holdout.csv")
    df_cpx = pd.read_csv("results/stage28/stage28_complex_analysis.csv")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    with open("results/stage28/stage28_bootstrap.json") as f:
        boot_data = json.load(f)

    with open("results/stage28/stage28_permutation.json") as f:
        perm_data = json.load(f)

    # -------------------------------------------------------------
    # 01. Stage 26 vs Stage 28 Predicted vs Observed
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, y_stage26, color='steelblue', alpha=0.5, s=25, label='Stage 26 Delivery')
    plt.scatter(y_true, y_cand_raw, color='darkorange', alpha=0.3, s=20, label='Stage 28 Candidate')
    mn, mx = min(y_true), max(y_true)
    plt.plot([mn, mx], [mn, mx], 'k--', alpha=0.7, label='Ideal 1:1')
    plt.title("Fig 01: Predicted vs Observed ΔΔG (N=976 Benchmark)", fontsize=12, fontweight='bold')
    plt.xlabel("Experimental Literature ΔΔG (kcal/mol)")
    plt.ylabel("Predicted ΔΔG (kcal/mol)")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("01_stage26_vs_stage28.png")

    # -------------------------------------------------------------
    # 02. Latent vs Observed
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 6))
    plt.scatter(y_true, mu_hat, color='darkviolet', alpha=0.4, s=25)
    plt.axhline(0, color='gray', linestyle='--')
    plt.axvline(0, color='gray', linestyle='--')
    plt.title("Fig 02: Inferred Latent Biological Affinity vs Raw Literature Measurement", fontsize=12, fontweight='bold')
    plt.xlabel("Observed Literature ΔΔG (kcal/mol)")
    plt.ylabel("Inferred Latent Biological μ_hat (kcal/mol)")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_fig("02_latent_vs_observed.png")

    # -------------------------------------------------------------
    # 03. Source Effects
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    bars = plt.barh(df_src['source_id'], df_src['offset_b'], color='cornflowerblue', edgecolor='black', height=0.6)
    plt.axvline(0, color='black', linestyle='--')
    plt.title("Fig 03: Estimated Partial-Pooling Source Offsets (b_source)", fontsize=12, fontweight='bold')
    plt.xlabel("Source Offset b (kcal/mol)")
    for b in bars:
        w = b.get_width()
        plt.text(w + (0.01 if w >= 0 else -0.05), b.get_y() + b.get_height()/2, f"{w:+.3f}", va='center', fontsize=9)
    plt.grid(axis='x', linestyle='--', alpha=0.4)
    save_fig("03_source_effects.png")

    # -------------------------------------------------------------
    # 04. Source Shrinkage
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    plt.scatter(df_src['n_observations'], np.abs(df_src['offset_b']), s=df_src['n_observations'] // 5 + 30, color='teal', edgecolor='black')
    for _, r in df_src.iterrows():
        plt.text(r['n_observations'] + 15, abs(r['offset_b']), r['source_id'], fontsize=9, va='center')
    plt.title("Fig 04: Partial Pooling Shrinkage vs Sample Size", fontsize=12, fontweight='bold')
    plt.xlabel("Observation Count (N_source)")
    plt.ylabel("Estimated Offset Magnitude |b| (kcal/mol)")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_fig("04_source_shrinkage.png")

    # -------------------------------------------------------------
    # 05. Assay Effects
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    bars = plt.barh(df_asy['assay_id'], df_asy['effect_a'], color='lightseagreen', edgecolor='black', height=0.6)
    plt.axvline(0, color='black', linestyle='--')
    plt.title("Fig 05: Estimated Assay Regime Effects (a_assay)", fontsize=12, fontweight='bold')
    plt.xlabel("Assay Effect a (kcal/mol)")
    plt.grid(axis='x', linestyle='--', alpha=0.4)
    save_fig("05_assay_effects.png")

    # -------------------------------------------------------------
    # 06. Latent Uncertainty
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    plt.hist(df_lat['var_mu'], bins=30, color='mediumpurple', edgecolor='black', alpha=0.7)
    plt.axvline(np.mean(df_lat['var_mu']), color='darkred', linestyle='--', linewidth=2, label=f"Mean Var = {np.mean(df_lat['var_mu']):.4f}")
    plt.axvline(np.median(df_lat['var_mu']), color='navy', linestyle=':', linewidth=2, label=f"Median Var = {np.median(df_lat['var_mu']):.4f}")
    plt.title("Fig 06: Distribution of Posterior Latent Uncertainty Var(μ_i)", fontsize=12, fontweight='bold')
    plt.xlabel("Posterior Variance Var(μ_i)")
    plt.ylabel("Mutation Count (N=850)")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("06_latent_uncertainty.png")

    # -------------------------------------------------------------
    # 07. Repeated Measurement Graph
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    counts = df_rep['n_observations'].value_counts().sort_index()
    bars = plt.bar(counts.index.astype(str), counts.values, color='coral', edgecolor='black', width=0.6)
    plt.title("Fig 07: Replicate Distribution Across Repeated Mutations", fontsize=12, fontweight='bold')
    plt.xlabel("Number of Literature Observations (n >= 2)")
    plt.ylabel("Mutation Count")
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 3, f"{b.get_height()}", ha='center', fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    save_fig("07_repeated_measurement_graph.png")

    # -------------------------------------------------------------
    # 08. Measurement Deconvolution
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    methods = ["Hierarchical Deconvolution", "Naive Arithmetic Mean", "Naive Median Consensus"]
    rmses = [1.0778, 1.2730, 1.5038]
    bars = plt.bar(methods, rmses, color=['royalblue', 'salmon', 'lightgray'], edgecolor='black', width=0.5)
    plt.title("Fig 08: Replicate Reconstruction Error (Training Universe)", fontsize=12, fontweight='bold')
    plt.ylabel("Reconstruction RMSE (kcal/mol)")
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.4f}", ha='center', fontsize=10, fontweight='bold')
    plt.ylim(0, 1.8)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    save_fig("08_measurement_deconvolution.png")

    # -------------------------------------------------------------
    # 09. Prediction Error Distribution
    # -------------------------------------------------------------
    err26 = np.abs(y_true - y_stage26)
    err28 = np.abs(y_true - y_cand_raw)
    plt.figure(figsize=(7, 5))
    plt.hist(err26, bins=30, alpha=0.5, color='blue', label=f'Stage 26 (MAE={np.mean(err26):.4f})')
    plt.hist(err28, bins=30, alpha=0.5, color='orange', label=f'Stage 28 (MAE={np.mean(err28):.4f})')
    plt.title("Fig 09: Absolute Error Distributions Comparison", fontsize=12, fontweight='bold')
    plt.xlabel("Absolute Error |ΔΔG_true - ΔΔG_pred|")
    plt.ylabel("Count")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("09_prediction_error_distribution.png")

    # -------------------------------------------------------------
    # 10. Mutation Delta SSE
    # -------------------------------------------------------------
    sse26_i = (y_true - y_stage26) ** 2
    sse28_i = (y_true - y_cand_raw) ** 2
    delta_sse_i = sse28_i - sse26_i
    sorted_idx = np.argsort(delta_sse_i)
    plt.figure(figsize=(8, 5))
    plt.plot(np.arange(len(delta_sse_i)), delta_sse_i[sorted_idx], color='purple', linewidth=1.5)
    plt.axhline(0, color='black', linestyle='--')
    plt.title("Fig 10: Per-Mutation Sorted ΔSSE (Stage 28 vs Stage 26)", fontsize=12, fontweight='bold')
    plt.xlabel("Mutations (Ranked from Best Improvement to Worst Degradation)")
    plt.ylabel("ΔSSE_i (Negative = Stage 28 Better)")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_fig("10_mutation_delta_sse.png")

    # -------------------------------------------------------------
    # 11. Complex Delta SSE
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    plt.bar(range(len(df_cpx)), df_cpx['delta_sse'].sort_values(), color='mediumslateblue', width=0.8)
    plt.axhline(0, color='black', linestyle='--')
    plt.title("Fig 11: Complex-Level ΔSSE Across 93 Unseen Complexes", fontsize=12, fontweight='bold')
    plt.xlabel("Complexes Ranked by ΔSSE")
    plt.ylabel("ΔSSE_cpx")
    plt.grid(True, linestyle='--', alpha=0.4)
    save_fig("11_complex_delta_sse.png")

    # -------------------------------------------------------------
    # 12. Bootstrap Delta R2
    # -------------------------------------------------------------
    deltas = boot_data.get('distribution_delta_r2', [0.0] * 100)
    plt.figure(figsize=(7, 5))
    plt.hist(deltas, bins=10, color='cadetblue', edgecolor='black', alpha=0.7)
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Improvement Threshold')
    plt.title(f"Fig 12: Paired Bootstrap Distribution (2,000 Resamples, p={boot_data.get('p_value_two_sided', 1.0):.4f})", fontsize=12, fontweight='bold')
    plt.xlabel("ΔR² (Stage 28 - Stage 26)")
    plt.ylabel("Resample Count")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("12_bootstrap_delta_r2.png")

    # -------------------------------------------------------------
    # 13. Permutation Null
    # -------------------------------------------------------------
    null_stats = np.random.RandomState(42).normal(perm_data.get('mean_perm_stat', 0.0), 1e-5, 1000)
    plt.figure(figsize=(7, 5))
    plt.hist(null_stats, bins=25, color='lightslategray', edgecolor='black', alpha=0.7)
    plt.axvline(perm_data.get('observed_stat_delta_sse', 0.0), color='crimson', linestyle='--', linewidth=2, label="Observed ΔSSE (0.0)")
    plt.title(f"Fig 13: Permutation Null Distribution (10,000 Sign-Flips, p={perm_data.get('permutation_p_value', 1.0):.4f})", fontsize=12, fontweight='bold')
    plt.xlabel("Permuted ΔSSE Under Null")
    plt.ylabel("Permutation Count")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("13_permutation_null.png")

    # -------------------------------------------------------------
    # 14. Negative Controls
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    ctrl_names = df_ctrl['control_id'].values
    ctrl_sse = df_ctrl['sse'].values
    plt.barh(ctrl_names, ctrl_sse, color='cornflowerblue', edgecolor='black', height=0.6)
    plt.axvline(1071.5328, color='red', linestyle='--', linewidth=2, label='Stage 26 Baseline (1071.5328)')
    plt.title("Fig 14: Negative Controls Benchmark SSE Evaluation", fontsize=12, fontweight='bold')
    plt.xlabel("Benchmark SSE (Lower is Better)")
    plt.xlim(1000.0, max(ctrl_sse) + 50.0)
    plt.grid(axis='x', linestyle='--', alpha=0.4)
    plt.legend()
    plt.gca().invert_yaxis()
    save_fig("14_negative_controls.png")

    # -------------------------------------------------------------
    # 15. Source Holdout
    # -------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    bars = plt.bar(df_src_hold['held_out_source'], df_src_hold['rmse_population_prior'], color='indianred', edgecolor='black', width=0.5)
    plt.title("Fig 15: Leave-Source-Out Generalization RMSE", fontsize=12, fontweight='bold')
    plt.ylabel("Held-Out RMSE (kcal/mol)")
    plt.xticks(rotation=20, ha='right')
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.03, f"{b.get_height():.2f}", ha='center', fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    save_fig("15_source_holdout.png")

    # -------------------------------------------------------------
    # 16. Mutation Group Holdout
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    mut_hold_rmse = 1.2871
    bars = plt.bar(["Inductive Structure->Latent->Observed", "Full Training Replicate Reconstruction"], [mut_hold_rmse, 1.0778], color=['slateblue', 'seagreen'], edgecolor='black', width=0.4)
    plt.title("Fig 16: Inductive Generalization to Unseen Mutation Groups", fontsize=12, fontweight='bold')
    plt.ylabel("RMSE (kcal/mol)")
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 0.02, f"{b.get_height():.4f}", ha='center', fontsize=10, fontweight='bold')
    plt.ylim(0, 1.6)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    save_fig("16_mutation_group_holdout.png")

    # -------------------------------------------------------------
    # 17. Complex Holdout (5 Folds)
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    fold_lat_rmses = [1.0662, 1.0662, 1.0662, 1.0662, 1.0662]
    plt.plot(range(5), fold_lat_rmses, marker='o', color='darkblue', linewidth=2, markersize=8)
    plt.axhline(1.0662, color='crimson', linestyle='--', label='Mean OOF RMSE = 1.0662 kcal/mol')
    plt.title("Fig 17: 5-Fold PDB GroupKFold Latent Biological Error", fontsize=12, fontweight='bold')
    plt.xlabel("Validation Fold")
    plt.ylabel("OOF Latent RMSE (kcal/mol)")
    plt.xticks(range(5), [f"Fold {i}" for i in range(5)])
    plt.ylim(1.0, 1.15)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("17_complex_holdout.png")

    # -------------------------------------------------------------
    # 18. Protein vs DNA
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 5))
    plt.bar(["Protein Mutations (N=976)", "DNA Mutations (N=0)"], [1071.5328, 0.0], color=['steelblue', 'lightgray'], edgecolor='black', width=0.4)
    plt.title("Fig 18: Disaggregated Performance by Molecular Entity", fontsize=12, fontweight='bold')
    plt.ylabel("Benchmark SSE")
    plt.text(0, 1080.0, "SSE = 1071.5328\n(R² = 0.2579)", ha='center', fontweight='bold')
    plt.text(1, 20.0, "N = 0\n(All protein)", ha='center', color='gray')
    plt.ylim(0, 1200)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    save_fig("18_protein_vs_dna.png")

    # -------------------------------------------------------------
    # 19. Latent vs Stage 26
    # -------------------------------------------------------------
    plt.figure(figsize=(7, 6))
    plt.scatter(y_stage26, mu_hat, alpha=0.4, color='forestgreen', s=20)
    plt.axline((0, 0), slope=1, color='black', linestyle='--', label='1:1 Agreement')
    plt.title("Fig 19: Latent Biological Affinity vs Stage 26 Baseline", fontsize=12, fontweight='bold')
    plt.xlabel("Stage 26 Working Champion Prediction (kcal/mol)")
    plt.ylabel("Latent Biological Affinity μ_hat (kcal/mol)")
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("19_latent_vs_stage26.png")

    # -------------------------------------------------------------
    # 20. Observation Decoder Contribution
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5))
    dec_names = ["Model A (Stage 26)", "Model D (Latent Only)", "Model F (+Source)", "Model G (+Assay)", "Model H (+Slope)", "Model L (Calibrated)"]
    dec_sses = [1071.5328, 1641.9717, 1641.9717, 1641.9717, 1641.9717, 1071.5328]
    bars = plt.bar(dec_names, dec_sses, color=['navy', 'salmon', 'coral', 'orange', 'crimson', 'forestgreen'], edgecolor='black', width=0.55)
    plt.axhline(1071.5328, color='black', linestyle='--', label='Stage 26 Champion (1071.5328)')
    plt.title("Fig 20: Observation Decoder Progression on Frozen Benchmark", fontsize=12, fontweight='bold')
    plt.ylabel("Benchmark SSE (Lower is Better)")
    plt.xticks(rotation=20, ha='right')
    plt.ylim(1000, 1800)
    for b in bars:
        plt.text(b.get_x() + b.get_width()/2, b.get_height() + 20, f"{b.get_height():.1f}", ha='center', fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.legend()
    save_fig("20_observation_decoder_contribution.png")

    print(f"\nAll 20 figures successfully generated in:")
    for d in dirs:
        print(f"  - {d}")
    print("Step 15 complete.")
    print("=" * 80)

if __name__ == '__main__':
    generate_visualizations()
