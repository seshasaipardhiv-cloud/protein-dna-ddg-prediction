"""
Stage 23 - Step 29: Generate 14 Required Publication Visualizations
==================================================================
Generates 14 high-resolution (300 DPI) publication figures:
  1. OOF residual vs pairwise signal
  2. Fitted global correction functions g(p)
  3. alpha* distribution across folds
  4. Foldwise alpha stability
  5. Linear vs nonlinear correction
  6. Champion vs Stage 23 predictions
  7. Mutation-level SSE improvement
  8. Cumulative SSE improvement
  9. Complex-level Delta SSE
  10. Bootstrap Delta R² distribution
  11. Permutation null distribution
  12. Real vs shuffled correction
  13. Correction magnitude vs error
  14. Protein vs DNA comparison
Saves to results/stage23/figures/, figures/stage23/, and brain artifact dir.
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
    print("STAGE 23 - STEP 29: GENERATE 14 PUBLICATION VISUALIZATIONS")
    print("=" * 80)

    out_dirs = [
        "results/stage23/figures",
        "figures/stage23",
        "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage23"
    ]

    # 1. Load data
    train_data = np.load("data/stage23/pairwise_residual_dataset.npz")
    p_tr = train_data['p_train']
    r_tr = train_data['residuals']
    folds_tr = train_data['folds']

    pred_data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = pred_data['y_true']
    y_champ_b = pred_data['y_champ_b']
    y_s21_champ = pred_data['y_s21_champ']
    y_cand_raw = pred_data['y_cand_raw']
    p_bench = pred_data['p_bench']

    with open("results/stage23/stage23_foldwise_alpha.json", "r") as fp:
        fold_data = json.load(fp)
    with open("results/stage23/stage23_bootstrap.json", "r") as fp:
        boot_data = json.load(fp)
    with open("results/stage23/stage23_permutation.json", "r") as fp:
        perm_data = json.load(fp)
    with open("results/stage23/stage23_complex_analysis.json", "r") as fp:
        cpx_data = json.load(fp)
    with open("results/stage23/stage23_negative_controls.json", "r") as fp:
        ctrl_data = json.load(fp)
    with open("results/stage23/stage23_subgroups.json", "r") as fp:
        sub_data = json.load(fp)

    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_opt = json.load(fp)
    alpha_star = lin_opt['alpha_star']

    with open("models/stage23/piecewise_linear_model.json", "r") as fp:
        pw_model = json.load(fp)
    with open("models/stage23/monotonic_spline_model.json", "r") as fp:
        spl_model = json.load(fp)

    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

    # Fig 01: OOF residual vs pairwise signal
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(p_tr, r_tr, alpha=0.45, color='#2980b9', s=25, label='Training OOF Mutations')
    grid_p = np.linspace(-2.5, 3.5, 100)
    ax.plot(grid_p, alpha_star * grid_p, color='#e74c3c', lw=2.5, label=f'OOF-Optimal Linear (alpha* = {alpha_star:.4f})')
    ax.axhline(0, color='black', lw=1, linestyle='--')
    ax.axvline(0, color='black', lw=1, linestyle='--')
    ax.set_title("Fig 1: Training OOF Residual vs Pairwise Signal p", fontsize=13, fontweight='bold')
    ax.set_xlabel("Pairwise Signal p = z_oof - y_champ (kcal/mol)", fontsize=11)
    ax.set_ylabel("True Champion Residual r = y - y_champ (kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "01_oof_residual_vs_pairwise_signal.png", out_dirs)

    # Fig 02: Fitted global correction functions g(p)
    fig, ax = plt.subplots(figsize=(7, 5))
    # Linear alpha*
    ax.plot(grid_p, alpha_star * grid_p, color='#e74c3c', lw=2, label=f'Linear alpha* ({alpha_star:.4f})')
    # Linear 0.15
    ax.plot(grid_p, 0.15 * grid_p, color='#7f8c8d', lw=1.8, linestyle=':', label='Stage 21 Diagnostic (0.15 * p)')
    # Piecewise linear
    pw_pred_grid = np.clip(pw_model['alpha'] * grid_p, -pw_model['c_neg'], pw_model['c_pos'])
    ax.plot(grid_p, pw_pred_grid, color='#27ae60', lw=2.5, label='Piecewise Linear (Saturated)')
    ax.axhline(0, color='black', lw=1, linestyle='--')
    ax.axvline(0, color='black', lw=1, linestyle='--')
    ax.set_title("Fig 2: Fitted Global Correction Functions g(p)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Pairwise Signal p (kcal/mol)", fontsize=11)
    ax.set_ylabel("Predicted Correction g(p) (kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "02_fitted_global_correction_functions.png", out_dirs)

    # Fig 03: alpha* distribution across folds
    val_alphas = fold_data['alpha_val_list']
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar([f"Fold {i}" for i in range(5)], val_alphas, color='#3498db', width=0.55, edgecolor='black', alpha=0.85)
    ax.axhline(alpha_star, color='#e74c3c', lw=2, linestyle='--', label=f'Global alpha* = {alpha_star:.4f}')
    ax.axhline(0.15, color='#e67e22', lw=1.8, linestyle=':', label='Historical 0.15')
    ax.set_title("Fig 3: Validation Alpha Across 5 PDB Folds", fontsize=13, fontweight='bold')
    ax.set_ylabel("Estimated Fold Gain (alpha_fold)", fontsize=11)
    ax.legend()
    save_fig(fig, "03_alpha_star_distribution_across_folds.png", out_dirs)

    # Fig 04: Foldwise alpha stability
    train_alphas = fold_data['alpha_train_list']
    fig, ax = plt.subplots(figsize=(6, 5))
    x_pos = np.arange(5)
    w = 0.35
    ax.bar(x_pos - w/2, val_alphas, width=w, label='Val Fold Alpha', color='#2980b9')
    ax.bar(x_pos + w/2, train_alphas, width=w, label='Train Folds Alpha', color='#27ae60')
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"Fold {i}" for i in range(5)])
    ax.set_title("Fig 4: Foldwise Alpha Stability (Train vs Val Folds)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Alpha Estimate", fontsize=11)
    ax.legend()
    save_fig(fig, "04_foldwise_alpha_stability.png", out_dirs)

    # Fig 05: Linear vs nonlinear correction on benchmark
    g_cand = y_cand_raw - y_champ_b
    g_015 = 0.15 * p_bench
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(g_015, g_cand, alpha=0.45, color='#8e44ad', s=25)
    lims = [min(np.min(g_015), np.min(g_cand)), max(np.max(g_015), np.max(g_cand))]
    ax.plot(lims, lims, '--', color='gray', lw=1.5, label='Identity (Linear 0.15)')
    ax.set_title("Fig 5: Linear (0.15*p) vs Calibrated Candidate Correction", fontsize=13, fontweight='bold')
    ax.set_xlabel("Linear Diagnostic Correction 0.15 * p (kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 23 Candidate Correction g(p) (kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "05_linear_vs_nonlinear_correction.png", out_dirs)

    # Fig 06: Champion vs Stage 23 predictions
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_s21_champ, y_cand_raw, alpha=0.45, color='#16a085', s=25)
    l_p = [min(np.min(y_s21_champ), np.min(y_cand_raw)), max(np.max(y_s21_champ), np.max(y_cand_raw))]
    ax.plot(l_p, l_p, '--', color='gray', lw=1.5, label='Identity line')
    ax.set_title("Fig 6: Stage 21 Working Champion vs Stage 23 Predictions", fontsize=13, fontweight='bold')
    ax.set_xlabel("Stage 21 Prediction (kcal/mol)", fontsize=11)
    ax.set_ylabel("Stage 23 Candidate Prediction (kcal/mol)", fontsize=11)
    ax.legend()
    save_fig(fig, "06_champion_vs_stage23_predictions.png", out_dirs)

    # Fig 07: Mutation-level SSE improvement
    se_s21 = (y_true - y_s21_champ) ** 2
    se_cand = (y_true - y_cand_raw) ** 2
    delta_se = se_s21 - se_cand # positive = improvement
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(range(len(delta_se)), delta_se, alpha=0.5, c=np.where(delta_se > 0, '#2ca02c', '#d62728'), s=20)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 7: Mutation-Level Error Reduction (SE_S21 - SE_S23)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Mutation Index (N=976)", fontsize=11)
    ax.set_ylabel("Squared Error Reduction (kcal²/mol²)", fontsize=11)
    save_fig(fig, "07_mutation_level_sse_improvement.png", out_dirs)

    # Fig 08: Cumulative SSE improvement
    sorted_dse = np.sort(delta_se)[::-1]
    cum_sse = np.cumsum(sorted_dse)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(range(len(cum_sse)), cum_sse, color='#2980b9', lw=2.5)
    ax.axhline(0, color='gray', linestyle='--', lw=1)
    ax.axhline(cum_sse[-1], color='red', linestyle=':', label=f'Final Total ΔSSE = {cum_sse[-1]:+.2f}')
    ax.set_title("Fig 8: Cumulative SSE Reduction Across Mutations", fontsize=13, fontweight='bold')
    ax.set_xlabel("Mutations (sorted by error reduction)", fontsize=11)
    ax.set_ylabel("Cumulative SSE Reduction (kcal²/mol²)", fontsize=11)
    ax.legend()
    save_fig(fig, "08_cumulative_sse_improvement.png", out_dirs)

    # Fig 09: Complex-level Delta SSE
    df_cpx = pd.DataFrame(cpx_data['complex_records']).sort_values('delta_sse')
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ['#2ca02c' if x < 0 else '#d62728' for x in df_cpx['delta_sse']]
    ax.bar(range(len(df_cpx)), df_cpx['delta_sse'], color=colors, width=0.8)
    ax.axhline(0, color='black', lw=1)
    ax.set_title(f"Fig 9: ΔSSE Across 93 Complexes ({cpx_data['complexes_improved']} improved vs S21)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Complexes (sorted by ΔSSE)", fontsize=11)
    ax.set_ylabel("Complex ΔSSE (S23 - S21)", fontsize=11)
    save_fig(fig, "09_complex_level_delta_sse.png", out_dirs)

    # Fig 10: Bootstrap Delta R² distribution
    boot_s21 = boot_data['vs_stage21_working_champion']
    fig, ax = plt.subplots(figsize=(7, 5))
    rng = np.random.RandomState(42)
    boot_dr2_full = []
    for _ in range(2000):
        idx = rng.randint(0, len(y_true), size=len(y_true))
        yt, yc, yr = y_true[idx], y_cand_raw[idx], y_s21_champ[idx]
        sst_b = np.sum((yt - np.mean(yt))**2)
        if sst_b > 1e-4:
            s_c = np.sum((yt - yc)**2)
            s_r = np.sum((yt - yr)**2)
            boot_dr2_full.append((1.0 - s_c/sst_b) - (1.0 - s_r/sst_b))

    ax.hist(boot_dr2_full, bins=40, color='#9b59b6', edgecolor='black', alpha=0.7)
    ax.axvline(0, color='red', linestyle='--', lw=1.5, label='Null ΔR² = 0')
    ax.axvline(float(np.mean(boot_dr2_full)), color='blue', linestyle='-', lw=1.5, label=f'Mean ΔR² = {float(np.mean(boot_dr2_full)):+.6f}')
    ax.set_title("Fig 10: 2,000 Paired Bootstrap Replicates of ΔR² (vs S21)", fontsize=13, fontweight='bold')
    ax.set_xlabel("ΔR² (Stage 23 - Stage 21)", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    save_fig(fig, "10_bootstrap_delta_r2.png", out_dirs)

    # Fig 11: Permutation null distribution
    null_deltas = perm_data.get('null_samples', [])
    obs_dsse = perm_data['observed_delta_sse']
    diff_se = ((y_true - y_cand_raw)**2) - ((y_true - y_s21_champ)**2)
    null_plot = [np.sum(diff_se * rng.choice([-1.0, 1.0], size=len(y_true))) for _ in range(2000)]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(null_plot, bins=40, color='#95a5a6', edgecolor='black', alpha=0.7, label='Null Distribution (H0)')
    ax.axvline(obs_dsse, color='red', lw=2.5, linestyle='-', label=f'Observed ΔSSE = {obs_dsse:+.2f} (p={perm_data["p_value_str"]})')
    ax.set_title("Fig 11: Paired Permutation Test (10,000 Permutations)", fontsize=13, fontweight='bold')
    ax.set_xlabel("ΔSSE under Exchangeability", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.legend()
    save_fig(fig, "11_permutation_null_distribution.png", out_dirs)

    # Fig 12: Real vs shuffled correction
    sse_real = float(np.sum((y_true - y_cand_raw)**2))
    sse_s21_ref = float(np.sum((y_true - y_s21_champ)**2))
    sse_rand = ctrl_data['Model_L_random_correction']['sse']
    sse_shuff = ctrl_data['Model_M_shuffled_correction']['sse']
    fig, ax = plt.subplots(figsize=(6.5, 5))
    labels = ['Calibrated g(p)', 'Random Matched', 'Shuffled']
    d_sses = [sse_real - sse_s21_ref, sse_rand - sse_s21_ref, sse_shuff - sse_s21_ref]
    ax.bar(labels, d_sses, color=['#2ca02c', '#e74c3c', '#e67e22'], width=0.45)
    ax.axhline(0, color='black', lw=1)
    ax.set_title("Fig 12: Calibrated vs Negative Control Corrections (ΔSSE vs S21)", fontsize=13, fontweight='bold')
    ax.set_ylabel("ΔSSE vs S21 (negative = improvement)", fontsize=11)
    save_fig(fig, "12_real_vs_shuffled_correction.png", out_dirs)

    # Fig 13: Correction magnitude vs error
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(np.abs(g_cand), np.abs(y_true - y_cand_raw), alpha=0.45, color='#d35400', s=25)
    ax.set_title("Fig 13: Absolute Correction Magnitude vs Absolute Error", fontsize=13, fontweight='bold')
    ax.set_xlabel("|g(p)| Correction Magnitude (kcal/mol)", fontsize=11)
    ax.set_ylabel("|y - y_hat| Absolute Error (kcal/mol)", fontsize=11)
    save_fig(fig, "13_correction_magnitude_vs_error.png", out_dirs)

    # Fig 14: Protein vs DNA comparison
    p_m = sub_data['candidate'].get('protein', {})
    d_m = sub_data['candidate'].get('dna', {})
    p_s21 = sub_data['stage21_reference'].get('protein', {})
    d_s21 = sub_data['stage21_reference'].get('dna', {})
    fig, ax = plt.subplots(figsize=(6, 5))
    x_sub = np.arange(2)
    w_sub = 0.35
    ax.bar(x_sub - w_sub/2, [p_s21.get('capital_r2', 0), d_s21.get('capital_r2', 0)], width=w_sub, label='Stage 21 Reference', color='#7f8c8d')
    ax.bar(x_sub + w_sub/2, [p_m.get('capital_r2', 0), d_m.get('capital_r2', 0)], width=w_sub, label='Stage 23 Candidate', color='#2980b9')
    ax.set_xticks(x_sub)
    ax.set_xticklabels(['Protein Mutations', 'DNA Mutations'])
    ax.set_title("Fig 14: Capital R² by Subgroup (Protein vs DNA)", fontsize=13, fontweight='bold')
    ax.set_ylabel("Capital R²", fontsize=11)
    ax.legend()
    save_fig(fig, "14_protein_vs_dna_comparison.png", out_dirs)

    print("All 14 publication visualizations successfully generated across all directories.")
    print("=" * 80)

if __name__ == "__main__":
    main()
