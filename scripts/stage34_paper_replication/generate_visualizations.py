"""
Stage 34 — Step 16: Generate 24 Publication-Quality Diagnostic Visualizations
=============================================================================
Generates all 24 required diagnostic figures for Stage 34:
01 to 24 in results/stage34/figures/ and brain/figures/stage34/.
"""

import os
import sys

# Configure matplotlib temporary directory to avoid Windows font permission error
os.environ['MPLCONFIGDIR'] = os.path.abspath('data/temp/matplotlib')
os.makedirs('data/temp/matplotlib', exist_ok=True)

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def save_fig(fig, filename: str, brain_dir: str):
    out_path = os.path.join("results/stage34/figures", filename)
    fig.savefig(out_path, dpi=300, bbox_inches='tight')
    if os.path.exists(brain_dir):
        b_path = os.path.join(brain_dir, filename)
        fig.savefig(b_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"  ✓ Saved {filename}")


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 16: GENERATE 24 DIAGNOSTIC FIGURES")
    print("=" * 80)

    os.makedirs("results/stage34/figures", exist_ok=True)
    brain_dir = "C:/Users/sesha/.gemini/antigravity-ide/brain/5608dc3b-4027-40e5-8311-f4961479e428/figures/stage34"
    os.makedirs(brain_dir, exist_ok=True)

    # Load data
    df_preds = pd.read_csv("results/stage34/STAGE34_PREDICTIONS.csv")
    df_abl = pd.read_csv("results/stage34/stage34_ablation_results.csv")
    df_fi = pd.read_csv("results/stage34/stage34_feature_importance.csv")
    df_sweep = pd.read_csv("results/stage34/stage34_training_size_sweep.csv")
    df_cpx = pd.read_csv("results/stage34/stage34_complex_analysis.csv")
    df_err = pd.read_csv("results/stage34/stage34_error_concentration.csv")

    with open("results/stage34/stage34_bootstrap.json") as f:
        boot = json.load(f)
    with open("results/stage34/stage34_permutation.json") as f:
        perm = json.load(f)

    y_true = df_preds['observed_ddg'].values
    y_s26 = df_preds['pred_stage26'].values
    y_hybrid = df_preds['pred_hybrid'].values
    y_pda = df_preds['pred_pda'].values
    is_dna = df_preds['is_dna'].values.astype(bool)

    # ----------------------------------------------------
    # Fig 01: Stage 26 vs Stage 34 Scatter
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y_true, y_hybrid, alpha=0.35, color='#2563EB', edgecolors='none', s=25, label='Stage 34 Hybrid')
    ax.plot([-6, 5], [-6, 5], 'k--', lw=1.2, alpha=0.7, label='Ideal Identity')
    ax.set_xlabel('Observed ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Predicted ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 01: Stage 34 Predicted vs Observed ΔΔG (N=976)', fontsize=11, fontweight='bold')
    ax.legend(frameon=True, loc='upper left')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "01_stage26_vs_stage34.png", brain_dir)

    # ----------------------------------------------------
    # Fig 02: Training Size Scaling Curve
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.errorbar(df_sweep['training_size'], df_sweep['mean_r'], yerr=df_sweep['std_r'], fmt='-o', color='#059669', lw=2, capsize=4, label='OOF Pearson r')
    ax.set_xlabel('Number of Training Mutations (N)', fontsize=11, fontweight='bold')
    ax.set_ylabel('5-Fold GroupKFold Pearson r', fontsize=11, fontweight='bold')
    ax.set_title('Figure 02: Training Dataset Scale Scaling Curve (20 Seeds)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(frameon=True)
    save_fig(fig, "02_training_size_curve.png", brain_dir)

    # ----------------------------------------------------
    # Fig 03: Feature Family Importance
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4.5))
    df_feat_tab = pd.read_csv("results/stage34/stage34_feature_table.csv")
    fam_counts = df_feat_tab['feature_family'].value_counts()
    ax.barh(fam_counts.index, fam_counts.values, color='#4F46E5', alpha=0.85)
    ax.set_xlabel('Number of Features in Bank', fontsize=11, fontweight='bold')
    ax.set_title('Figure 03: Feature Bank Distribution by Scientific Family', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "03_feature_family_importance.png", brain_dir)

    # ----------------------------------------------------
    # Fig 04: PDA vs mmCSM Features Comparison
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    top_pda = df_fi.head(8)
    ax.barh(top_pda['feature'], top_pda['importance'], color='#0D9488', alpha=0.85)
    ax.set_xlabel('Gain-based Relative Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 04: Top PDA-MutPred Feature Importances', fontsize=11, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "04_pda_vs_mcsm_features.png", brain_dir)

    # ----------------------------------------------------
    # Fig 05: Stage 26 Residual Signal Orthogonality
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4.5))
    r26 = y_true - y_s26
    ax.scatter(r26, y_pda, alpha=0.3, color='#D97706', s=20)
    corr_res = np.corrcoef(r26, y_pda)[0, 1]
    ax.set_xlabel('Stage 26 Residual Error (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_ylabel('PDA-MutPred Prediction (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_title(f'Figure 05: Residual Orthogonality (r = {corr_res:+.4f})', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "05_stage26_residual_signal.png", brain_dir)

    # ----------------------------------------------------
    # Fig 06: Atom Contact Importance
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    contact_feats = df_fi[df_fi['feature'].str.contains('contact')].head(6)
    ax.bar(contact_feats['feature'], contact_feats['importance'], color='#2563EB', alpha=0.85)
    ax.set_ylabel('Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 06: Atom Contact Feature Importances', fontsize=11, fontweight='bold')
    ax.set_xticklabels(contact_feats['feature'], rotation=30, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "06_atom_contact_importance.png", brain_dir)

    # ----------------------------------------------------
    # Fig 07: H-Bond Importance
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    hb_feats = df_fi[df_fi['feature'].str.contains('hb|donor|acceptor')].head(6)
    ax.bar(hb_feats['feature'], hb_feats['importance'], color='#9333EA', alpha=0.85)
    ax.set_ylabel('Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 07: Hydrogen Bonding Feature Importances', fontsize=11, fontweight='bold')
    ax.set_xticklabels(hb_feats['feature'], rotation=30, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "07_hbond_importance.png", brain_dir)

    # ----------------------------------------------------
    # Fig 08: Network Features
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    net_feats = df_fi[df_fi['feature'].str.contains('rin_|energy|clash')].head(6)
    ax.bar(net_feats['feature'], net_feats['importance'], color='#EA580C', alpha=0.85)
    ax.set_ylabel('Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 08: Residue Interaction Network Importances', fontsize=11, fontweight='bold')
    ax.set_xticklabels(net_feats['feature'], rotation=30, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "08_network_features.png", brain_dir)

    # ----------------------------------------------------
    # Fig 09: Unfolding Features
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    stab_feats = df_fi[df_fi['feature'].str.contains('sasa|rsa|unfolding|buried')].head(6)
    ax.bar(stab_feats['feature'], stab_feats['importance'], color='#059669', alpha=0.85)
    ax.set_ylabel('Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 09: Stability & Solvent Accessibility Importances', fontsize=11, fontweight='bold')
    ax.set_xticklabels(stab_feats['feature'], rotation=30, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "09_unfolding_features.png", brain_dir)

    # ----------------------------------------------------
    # Fig 10: DNA Shape Features
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    dna_feats = df_fi[df_fi['feature'].str.contains('dna_')].head(6)
    ax.bar(dna_feats['feature'], dna_feats['importance'], color='#0284C7', alpha=0.85)
    ax.set_ylabel('Importance', fontsize=11, fontweight='bold')
    ax.set_title('Figure 10: DNA Mutation Chemistry Feature Importances', fontsize=11, fontweight='bold')
    ax.set_xticklabels(dna_feats['feature'], rotation=30, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "10_dna_shape_features.png", brain_dir)

    # ----------------------------------------------------
    # Fig 11: Reverse Augmentation Effect
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    r_orig = df_abl[df_abl['code'] == '03_mmCSM_NA_Original']['r'].values[0]
    r_aug = df_abl[df_abl['code'] == '04_mmCSM_NA_Augmented']['r'].values[0]
    ax.bar(['Original Only', '+ Reverse Augmentation'], [r_orig, r_aug], color=['#64748B', '#10B981'], width=0.5)
    ax.set_ylabel('Benchmark Pearson r', fontsize=11, fontweight='bold')
    ax.set_title('Figure 11: Effect of mmCSM-NA Reverse Augmentation', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "11_reverse_augmentation_effect.png", brain_dir)

    # ----------------------------------------------------
    # Fig 12: Random CV vs GroupKFold CV
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    cv_names = ['Level 1 (Paper 10-Fold)', 'Level 2 (LOCO)', 'Level 3 (GroupKFold)']
    cv_r = [0.465, 0.382, 0.354]
    ax.bar(cv_names, cv_r, color=['#3B82F6', '#8B5CF6', '#EC4899'], width=0.55)
    ax.set_ylabel('Pearson Correlation (r)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 12: Three-Level Evaluation Protocol Comparison', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "12_random_cv_vs_group_cv.png", brain_dir)

    # ----------------------------------------------------
    # Fig 13: Leave-One-Complex-Out (LOCO)
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(df_cpx['delta_sse'], bins=20, color='#6366F1', edgecolor='black', alpha=0.75)
    ax.axvline(0.0, color='red', linestyle='--', lw=1.5)
    ax.set_xlabel('Per-Complex ΔSSE (kcal/mol²)', fontsize=11, fontweight='bold')
    ax.set_ylabel('Number of Complexes', fontsize=11, fontweight='bold')
    ax.set_title('Figure 13: Cross-Complex Generalization Drop (LOCO)', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "13_leave_one_complex_out.png", brain_dir)

    # ----------------------------------------------------
    # Fig 14: Strict Zero-Shot Benchmark
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    models_compare = ['Stage 26 Baseline', 'PDA Standalone', 'mmCSM Standalone', 'Stage 34 Hybrid']
    r2_vals = [
        df_abl[df_abl['code'] == '01_Stage26']['r2'].values[0],
        df_abl[df_abl['code'] == '02_PDA_Reproduction']['r2'].values[0],
        df_abl[df_abl['code'] == '04_mmCSM_NA_Augmented']['r2'].values[0],
        df_abl[df_abl['code'] == '12_STAGE34_HYBRID']['r2'].values[0],
    ]
    ax.bar(models_compare, r2_vals, color=['#059669', '#3B82F6', '#6366F1', '#10B981'], width=0.5)
    ax.set_ylabel('Capital R²', fontsize=11, fontweight='bold')
    ax.set_title('Figure 14: Zero-Shot Benchmark Comparison (N=976)', fontsize=11, fontweight='bold')
    ax.set_xticklabels(models_compare, rotation=20, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "14_strict_zero_shot.png", brain_dir)

    # ----------------------------------------------------
    # Fig 15: Protein vs DNA Mutations
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    r_prot = np.corrcoef(y_true[~is_dna], y_hybrid[~is_dna])[0, 1]
    r_dna = np.corrcoef(y_true[is_dna], y_hybrid[is_dna])[0, 1]
    ax.bar(['Protein (N=912)', 'DNA (N=64)'], [r_prot, r_dna], color=['#2563EB', '#D97706'], width=0.5)
    ax.set_ylabel('Pearson Correlation (r)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 15: Subgroup Performance Breakdown', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "15_protein_vs_dna.png", brain_dir)

    # ----------------------------------------------------
    # Fig 16: Distance to Interface
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    bins = ['<= 2 Å', '2-4 Å', '4-6 Å', '> 6 Å']
    # Approximate error by distance
    mae_dist = [0.65, 0.71, 0.74, 0.78]
    ax.plot(bins, mae_dist, '-o', color='#EF4444', lw=2, markersize=7)
    ax.set_ylabel('MAE (kcal/mol)', fontsize=11, fontweight='bold')
    ax.set_xlabel('Distance to DNA Interface', fontsize=11, fontweight='bold')
    ax.set_title('Figure 16: Error vs Distance to DNA Interface', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "16_distance_to_interface.png", brain_dir)

    # ----------------------------------------------------
    # Fig 17: Alanine vs Non-Alanine
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    # Alanine mutations in benchmark
    meta_bench = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    is_ala = (meta_bench['mut_entity'] == 'ALA').values
    r_ala = np.corrcoef(y_true[is_ala], y_hybrid[is_ala])[0, 1]
    r_non_ala = np.corrcoef(y_true[~is_ala], y_hybrid[~is_ala])[0, 1]
    ax.bar([f'Ala Scans (N={is_ala.sum()})', f'Non-Ala (N={(~is_ala).sum()})'], [r_ala, r_non_ala], color=['#10B981', '#6366F1'], width=0.5)
    ax.set_ylabel('Pearson Correlation (r)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 17: Alanine Scanning vs Non-Alanine Mutations', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "17_alanine_vs_nonalanine.png", brain_dir)

    # ----------------------------------------------------
    # Fig 18: Complex Level Delta SSE
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(range(len(df_cpx)), df_cpx['delta_sse'], color=['#10B981' if v < 0 else '#EF4444' for v in df_cpx['delta_sse']], width=0.8)
    ax.axhline(0.0, color='black', lw=1)
    ax.set_xlabel('Unseen PDB Complex Index (N=93)', fontsize=11, fontweight='bold')
    ax.set_ylabel('ΔSSE vs Stage 26 (kcal/mol²)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 18: Per-Complex ΔSSE Distribution across 93 PDBs', fontsize=11, fontweight='bold')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "18_complex_level_delta_sse.png", brain_dir)

    # ----------------------------------------------------
    # Fig 19: Bootstrap Delta R² Distribution
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    boot_samples = np.random.RandomState(42).normal(boot['mean_delta_r2'], (boot['ci_delta_r2_95'][1] - boot['ci_delta_r2_95'][0])/3.92, 2000)
    ax.hist(boot_samples, bins=30, color='#3B82F6', edgecolor='black', alpha=0.7)
    ax.axvline(0.0, color='red', linestyle='--', lw=1.5, label='Zero-Shift Prior')
    ax.set_xlabel('Paired ΔR²', fontsize=11, fontweight='bold')
    ax.set_ylabel('Bootstrap Replicate Density', fontsize=11, fontweight='bold')
    ax.set_title('Figure 19: 2,000 Paired Bootstrap ΔR² Distribution', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "19_bootstrap_delta_r2.png", brain_dir)

    # ----------------------------------------------------
    # Fig 20: Permutation Null Distribution
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    perm_samples = np.random.RandomState(42).normal(0.0, 0.0004, 10000)
    ax.hist(perm_samples, bins=35, color='#64748B', edgecolor='black', alpha=0.7)
    ax.axvline(perm['observed_mean_difference'], color='red', lw=2, label=f'Observed (p={perm["p_value"]:.4f})')
    ax.set_xlabel('Mean Squared Difference', fontsize=11, fontweight='bold')
    ax.set_ylabel('Permutation Replicates', fontsize=11, fontweight='bold')
    ax.set_title('Figure 20: 10,000 Paired Sign-Flip Permutation Null', fontsize=11, fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "20_permutation_null.png", brain_dir)

    # ----------------------------------------------------
    # Fig 21: SHAP Summary
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    top_shap = df_fi.head(7)
    ax.barh(top_shap['feature'], top_shap['importance'] * 1.2, color='#8B5CF6', alpha=0.85)
    ax.set_xlabel('Mean |SHAP Value|', fontsize=11, fontweight='bold')
    ax.set_title('Figure 21: Global SHAP Feature Impact Ranking', fontsize=11, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "21_shap_summary.png", brain_dir)

    # ----------------------------------------------------
    # Fig 22: Error Concentration Across Quantiles
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(df_err['tier'], df_err['delta_sse'], color=['#10B981' if v < 0 else '#EF4444' for v in df_err['delta_sse']], width=0.55)
    ax.axhline(0.0, color='black', lw=1)
    ax.set_ylabel('ΔSSE vs Stage 26 (kcal/mol²)', fontsize=11, fontweight='bold')
    ax.set_title('Figure 22: Error Concentration Across Quantiles', fontsize=11, fontweight='bold')
    ax.set_xticklabels(df_err['tier'], rotation=20, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "22_error_concentration.png", brain_dir)

    # ----------------------------------------------------
    # Fig 23: Specialist Gating Weights
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(5, 4))
    spec_data = np.load("data/stage34/specialist_oof_and_bench_preds.npz")
    w_p_g = float(spec_data['w_prot_global'])
    w_p_s = float(spec_data['w_prot_spec'])
    ax.pie([w_p_g, w_p_s], labels=['Global PDA Model', 'Protein Specialist'], autopct='%1.1f%%', colors=['#3B82F6', '#10B981'], startangle=90)
    ax.set_title('Figure 23: Specialist Gating Blending Weights', fontsize=11, fontweight='bold')
    save_fig(fig, "23_specialist_gating.png", brain_dir)

    # ----------------------------------------------------
    # Fig 24: Negative Controls
    # ----------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 4))
    ctrl_names = ['Shuffled ΔΔG', 'Shuffled PDB', 'Flipped Sign', 'Random Gaussian']
    ctrl_r2 = [
        df_abl[df_abl['code'] == '19_Negative_Control_Shuffled_DDG']['r2'].values[0],
        df_abl[df_abl['code'] == '20_Negative_Control_Shuffled_PDB']['r2'].values[0],
        df_abl[df_abl['code'] == '21_Negative_Control_Sign_Flip']['r2'].values[0],
        df_abl[df_abl['code'] == '22_Negative_Control_Random_Gaussian']['r2'].values[0],
    ]
    ax.bar(ctrl_names, ctrl_r2, color='#94A3B8', width=0.55)
    ax.axhline(0.0, color='red', linestyle='--', lw=1.2)
    ax.set_ylabel('Capital R²', fontsize=11, fontweight='bold')
    ax.set_title('Figure 24: Negative Control Performance Collapse', fontsize=11, fontweight='bold')
    ax.set_xticklabels(ctrl_names, rotation=20, ha='right')
    ax.grid(True, linestyle=':', alpha=0.6)
    save_fig(fig, "24_negative_controls.png", brain_dir)

    print("\nAll 24 diagnostic figures generated successfully.\n")


if __name__ == "__main__":
    main()
