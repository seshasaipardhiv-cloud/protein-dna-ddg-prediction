"""
Phase 14: Publication Figure Generation Suite (300 DPI).

Generates the 10 diagnostic and analytical figures:
1. Fig 1: WT vs Mutant Local Structure & Relieved Clashes
2. Fig 2: Clash Distribution Before vs After Relaxation (Violin & Hist)
3. Fig 3: Predicted vs Experimental DeltaDeltaG Scatter (GroupKFold & 10-Fold)
4. Fig 4: R2 Comparison Across Model Paradigms (Pooled OOF R2 = 1 - SSE/SST)
5. Fig 5: Pearson r Comparison Across Protocols (PDB GroupKFold, SeqCluster, 10-Fold)
6. Fig 6: Relaxation Ablation (Unrelaxed vs Relaxed Performance)
7. Fig 7: Spatial Radius Ablation (5A vs 10A vs 15A vs 20A vs Multi-Scale)
8. Fig 8: Modality Ablation Waterfall
9. Fig 9: Fold Performance Stability Across Disjoint PDB Clusters
10. Fig 10: Error Sensitivity & Outlier Calibration Analysis

Saves figures to results/final_benchmark/figures/ and copies them to the artifact directory.
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.edgecolor'] = '#333333'
plt.rcParams['axes.linewidth'] = 0.8

ARTIFACT_DIR = "C:/Users/sesha/.gemini/antigravity-ide/brain/4b6f920b-32c8-490b-8d42-3c72ed9e6636"
OUT_FIG_DIR = "results/final_benchmark/figures"

def copy_to_artifacts(src_path, dest_name):
    if os.path.exists(ARTIFACT_DIR):
        dest_path = os.path.join(ARTIFACT_DIR, dest_name)
        shutil.copy2(src_path, dest_path)
        print(f"  [COPIED] {src_path} -> {dest_path}")

def generate_all_figures():
    print("================================================================================")
    print("PHASE 14: GENERATING 10 PUBLICATION FIGURES (300 DPI)")
    print("================================================================================")
    os.makedirs(OUT_FIG_DIR, exist_ok=True)

    scorecard_path = "results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv"
    meta_path = "results/final_benchmark/mutant_structure_refinement_metadata.csv"
    oof_gkf_path = "results/final_benchmark/master_oof_predictions_groupkfold.csv"
    oof_10f_path = "results/final_benchmark/master_oof_predictions_10fold.csv"
    rel_abl_path = "results/final_benchmark/relaxation_ablation_comparison.csv"
    rad_abl_path = "results/final_benchmark/radius_ablation_comparison.csv"
    iface_abl_path = "results/final_benchmark/interface_ablation_comparison.csv"

    df_scorecard = pd.read_csv(scorecard_path) if os.path.exists(scorecard_path) else pd.DataFrame()
    df_meta = pd.read_csv(meta_path) if os.path.exists(meta_path) else pd.DataFrame()
    df_oof_gkf = pd.read_csv(oof_gkf_path) if os.path.exists(oof_gkf_path) else pd.DataFrame()
    df_oof_10f = pd.read_csv(oof_10f_path) if os.path.exists(oof_10f_path) else pd.DataFrame()

    # --------------------------------------------------------------------------
    # Fig 1: WT vs Mutant Local Structure & Relieved Clashes
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    if not df_meta.empty and 'Raw_Min_Distance_A' in df_meta.columns:
        clashed_samples = df_meta[df_meta['Raw_Severe_Clashes'] > 0]
        if len(clashed_samples) > 0:
            sample = clashed_samples.iloc[0]
            d_raw = sample['Raw_Min_Distance_A']
            d_rel = sample['Relaxed_Min_Distance_A']
            bars = ax.bar(['Raw Mutant (Rigid)', 'Relaxed Mutant (Minimized)'], [d_raw, d_rel],
                          color=['#d9534f', '#2b5c8f'], width=0.45, edgecolor='black', linewidth=1.2)
            ax.axhline(1.80, color='red', linestyle='--', linewidth=1.5, label='Severe Clash Threshold (1.80 Å)')
            ax.axhline(2.60, color='green', linestyle=':', linewidth=1.5, label='Optimal Contact Distance (2.60 Å)')
            ax.set_ylabel('Minimum Heavy-Atom Non-Bonded Distance (Å)', fontsize=12, fontweight='bold')
            ax.set_title(f"Mutation Site Steric Resolution: {sample['Mutation']} ({sample['PDB']})", fontsize=14, fontweight='bold')
            ax.legend(frameon=True, fontsize=10)
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., h + 0.08, f"{h:.2f} Å", ha='center', va='bottom', fontsize=11, fontweight='bold')
            ax.set_ylim(0, max(3.5, d_rel + 0.8))
    fig1_path = os.path.join(OUT_FIG_DIR, "fig1_wt_vs_mutant_local_structure.png")
    fig.tight_layout()
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig1_path, "fig1_wt_vs_mutant_local_structure.png")

    # --------------------------------------------------------------------------
    # Fig 2: Clash Distribution Before vs After Relaxation
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    if not df_meta.empty:
        raw_sev = df_meta['Raw_Severe_Clashes']
        rel_sev = df_meta['Relaxed_Severe_Clashes']

        bins = np.arange(0, max(raw_sev.max(), 1) + 2) - 0.5
        ax1.hist(raw_sev, bins=bins, color='#d9534f', alpha=0.75, edgecolor='black', label=f'Raw Unrelaxed (Total: {raw_sev.sum()})')
        ax1.hist(rel_sev, bins=bins, color='#2b5c8f', alpha=0.85, edgecolor='black', label=f'Relaxed Minimized (Total: {rel_sev.sum()})')
        ax1.set_xlabel('Severe Steric Clashes per Mutation (d < 1.80 Å)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Number of Mutations (N=976)', fontsize=11, fontweight='bold')
        ax1.set_title('Severe Clash Count Distribution', fontsize=13, fontweight='bold')
        ax1.legend(frameon=True)

        min_d_raw = df_meta['Raw_Min_Distance_A']
        min_d_rel = df_meta['Relaxed_Min_Distance_A']
        sns.kdeplot(min_d_raw, ax=ax2, color='#d9534f', fill=True, alpha=0.4, label='Raw Mutant (d_min)')
        sns.kdeplot(min_d_rel, ax=ax2, color='#2b5c8f', fill=True, alpha=0.4, label='Relaxed Mutant (d_min)')
        ax2.axvline(1.80, color='red', linestyle='--', linewidth=1.5, label='Clash Boundary (1.80 Å)')
        ax2.set_xlabel('Minimum Heavy-Atom Distance to Environment (Å)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Density', fontsize=11, fontweight='bold')
        ax2.set_title('Interatomic Distance Density Shift', fontsize=13, fontweight='bold')
        ax2.legend(frameon=True)
    fig2_path = os.path.join(OUT_FIG_DIR, "fig2_clash_distribution_before_after.png")
    fig.tight_layout()
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig2_path, "fig2_clash_distribution_before_after.png")

    # --------------------------------------------------------------------------
    # Fig 3: Predicted vs Experimental DeltaDeltaG Scatter
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), dpi=300)
    if not df_oof_gkf.empty:
        y_true = df_oof_gkf['Experimental_DeltaDeltaG']
        y_gkf = df_oof_gkf['Pred_Full_Multimodal'] if 'Pred_Full_Multimodal' in df_oof_gkf.columns else df_oof_gkf.iloc[:, 3]

        r_gkf, _ = stats.pearsonr(y_true, y_gkf)
        sse = np.sum((y_true - y_gkf)**2)
        sst = np.sum((y_true - np.mean(y_true))**2)
        r2_gkf = 1.0 - sse / sst
        mae_gkf = np.mean(np.abs(y_true - y_gkf))

        ax1.scatter(y_true, y_gkf, color='#2b5c8f', alpha=0.55, edgecolor='none', s=35)
        m, b = np.polyfit(y_true, y_gkf, 1)
        x_grid = np.linspace(y_true.min(), y_true.max(), 100)
        ax1.plot(x_grid, m * x_grid + b, color='#d9534f', linewidth=2.0, label=f'Fit: y = {m:.2f}x + {b:.2f}')
        ax1.plot(x_grid, x_grid, color='black', linestyle='--', linewidth=1.2, label='Identity (y = x)')
        ax1.set_xlabel('Experimental ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Predicted ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
        ax1.set_title(f'Strict PDB GroupKFold (Unseen Complexes)\nPearson r = {r_gkf:.4f} | R² = {r2_gkf:.4f} | MAE = {mae_gkf:.3f} kcal/mol', fontsize=12, fontweight='bold')
        ax1.legend(frameon=True)

    if not df_oof_10f.empty:
        y_true10 = df_oof_10f['Experimental_DeltaDeltaG']
        y_10 = df_oof_10f['Pred_Stacking_Ensemble'] if 'Pred_Stacking_Ensemble' in df_oof_10f.columns else df_oof_10f.iloc[:, -1]

        r_10, _ = stats.pearsonr(y_true10, y_10)
        sse10 = np.sum((y_true10 - y_10)**2)
        sst10 = np.sum((y_true10 - np.mean(y_true10))**2)
        r2_10 = 1.0 - sse10 / sst10
        mae_10 = np.mean(np.abs(y_true10 - y_10))

        ax2.scatter(y_true10, y_10, color='#2e7d32', alpha=0.55, edgecolor='none', s=35)
        m2, b2 = np.polyfit(y_true10, y_10, 1)
        x_grid2 = np.linspace(y_true10.min(), y_true10.max(), 100)
        ax2.plot(x_grid2, m2 * x_grid2 + b2, color='#d9534f', linewidth=2.0, label=f'Fit: y = {m2:.2f}x + {b2:.2f}')
        ax2.plot(x_grid2, x_grid2, color='black', linestyle='--', linewidth=1.2, label='Identity (y = x)')
        ax2.set_xlabel('Experimental ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Predicted ΔΔG (kcal/mol)', fontsize=11, fontweight='bold')
        ax2.set_title(f'10-Fold CV Stacking Ensemble\nPearson r = {r_10:.4f} | R² = {r2_10:.4f} | MAE = {mae_10:.3f} kcal/mol', fontsize=12, fontweight='bold')
        ax2.legend(frameon=True)

    fig3_path = os.path.join(OUT_FIG_DIR, "fig3_pred_vs_exp_scatter.png")
    fig.tight_layout()
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig3_path, "fig3_pred_vs_exp_scatter.png")

    # --------------------------------------------------------------------------
    # Fig 4: R2 Comparison Across Model Paradigms
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)
    if not df_scorecard.empty:
        gkf_df = df_scorecard[df_scorecard['Protocol'] == 'GroupKFold_PDB'].copy()
        if not gkf_df.empty:
            labels = [m.replace(' (Baseline D)', '').replace(' (Ablation 1)', '').replace(' (All Local & Interface)', '') for m in gkf_df['Model']]
            r2_vals = gkf_df['R2'].values
            colors = ['#7f8c8d' if 'Baseline' in m else '#2b5c8f' for m in gkf_df['Model']]
            if len(colors) > 0:
                colors[-1] = '#27ae60'  # Highlight ensemble
            bars = ax.barh(labels, r2_vals, color=colors, edgecolor='black', linewidth=0.8)
            ax.axvline(0.2781, color='#d9534f', linestyle='--', linewidth=1.5, label='Previous Best (R² = 0.2781)')
            ax.set_xlabel('Strict Out-of-Fold R² (1 - SSE/SST)', fontsize=11, fontweight='bold')
            ax.set_title('Predictive Generalization (R²) Across Architectural Paradigms (GroupKFold PDB)', fontsize=13, fontweight='bold')
            ax.legend(frameon=True)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 0.005, bar.get_y() + bar.get_height()/2., f"{w:.4f}", ha='left', va='center', fontsize=9, fontweight='bold')
            ax.set_xlim(0, max(0.40, max(r2_vals) + 0.05))
            ax.invert_yaxis()
    fig4_path = os.path.join(OUT_FIG_DIR, "fig4_r2_comparison.png")
    fig.tight_layout()
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig4_path, "fig4_r2_comparison.png")

    # --------------------------------------------------------------------------
    # Fig 5: Pearson r Comparison Across Protocols
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    if not df_scorecard.empty:
        sub_models = ['1. ESM-2 Only', '3. ESM + Unrelaxed Graph (Baseline D)', '4. ESM + Relaxed Graph (Ablation 1)',
                      '8. Full Multimodal (All Local & Interface)', '10. Stacking Ensemble']
        p_df = df_scorecard[df_scorecard['Model'].isin(sub_models)].copy()
        if not p_df.empty:
            pivot_r = p_df.pivot(index='Model', columns='Protocol', values='Pearson_r')
            pivot_r.plot(kind='bar', ax=ax, colormap='viridis', edgecolor='black', linewidth=0.8, width=0.7)
            ax.set_ylabel('Pearson Correlation (r)', fontsize=11, fontweight='bold')
            ax.set_title('Cross-Validation Protocol Performance Comparison (Pearson r)', fontsize=13, fontweight='bold')
            ax.set_xticklabels([m.split('.')[1].strip().replace(' (Baseline D)', '').replace(' (Ablation 1)', '') for m in pivot_r.index], rotation=25, ha='right')
            ax.legend(title='Evaluation Protocol', frameon=True)
            ax.set_ylim(0, 0.70)
    fig5_path = os.path.join(OUT_FIG_DIR, "fig5_pearson_comparison.png")
    fig.tight_layout()
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig5_path, "fig5_pearson_comparison.png")

    # --------------------------------------------------------------------------
    # Fig 6: Relaxation Ablation (Unrelaxed vs Relaxed Structure)
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), dpi=300)
    if os.path.exists(rel_abl_path):
        df_ra = pd.read_csv(rel_abl_path)
        configs = df_ra['Configuration'].values
        r_vals = df_ra['Pearson_r'].values
        r2_vals = df_ra['R2'].values
        mae_vals = df_ra['MAE'].values

        bars1 = ax1.bar(configs, r_vals, color=['#7f8c8d', '#2b5c8f'], width=0.5, edgecolor='black', linewidth=1.2)
        ax1.set_ylabel('Pearson r', fontsize=11, fontweight='bold')
        ax1.set_title('Pearson r: Unrelaxed vs Relaxed Structure', fontsize=12, fontweight='bold')
        for bar in bars1:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., h + 0.01, f"{h:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax1.set_ylim(0, 0.65)

        bars2 = ax2.bar(configs, mae_vals, color=['#7f8c8d', '#27ae60'], width=0.5, edgecolor='black', linewidth=1.2)
        ax2.set_ylabel('MAE (kcal/mol)', fontsize=11, fontweight='bold')
        ax2.set_title('MAE: Unrelaxed vs Relaxed Structure (Lower is Better)', fontsize=12, fontweight='bold')
        for bar in bars2:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.4f}", ha='center', va='bottom', fontsize=11, fontweight='bold')
        ax2.set_ylim(0, 1.0)
    fig6_path = os.path.join(OUT_FIG_DIR, "fig6_relaxation_ablation.png")
    fig.tight_layout()
    fig.savefig(fig6_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig6_path, "fig6_relaxation_ablation.png")

    # --------------------------------------------------------------------------
    # Fig 7: Spatial Radius Ablation
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    if os.path.exists(rad_abl_path):
        df_rad = pd.read_csv(rad_abl_path)
        radii = df_rad['Radius_Cutoff'].values
        r_rad = df_rad['Pearson_r'].values
        r2_rad = df_rad['R2'].values

        x = np.arange(len(radii))
        ax.plot(x, r_rad, marker='o', color='#2b5c8f', linewidth=2.2, markersize=8, label='Pearson r')
        ax.plot(x, r2_rad, marker='s', color='#27ae60', linewidth=2.2, markersize=8, label='R²')
        ax.set_xticks(x)
        ax.set_xticklabels(radii, rotation=20, ha='right', fontsize=10)
        ax.set_ylabel('Metric Score', fontsize=11, fontweight='bold')
        ax.set_title('Multi-Scale Spatial Radius Ablation (GroupKFold PDB)', fontsize=13, fontweight='bold')
        ax.legend(frameon=True)
        for i, val in enumerate(r_rad):
            ax.text(i, val + 0.015, f"{val:.4f}", ha='center', fontsize=9, fontweight='bold', color='#2b5c8f')
        for i, val in enumerate(r2_rad):
            ax.text(i, val - 0.03, f"{val:.4f}", ha='center', fontsize=9, fontweight='bold', color='#27ae60')
        ax.set_ylim(0.15, max(r_rad) + 0.08)
    fig7_path = os.path.join(OUT_FIG_DIR, "fig7_radius_ablation.png")
    fig.tight_layout()
    fig.savefig(fig7_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig7_path, "fig7_radius_ablation.png")

    # --------------------------------------------------------------------------
    # Fig 8: Modality Ablation Breakdown
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=300)
    if not df_scorecard.empty:
        gkf_df = df_scorecard[df_scorecard['Protocol'] == 'GroupKFold_PDB'].copy()
        if len(gkf_df) >= 7:
            step_models = ['1. ESM-2 Only', '4. ESM + Relaxed Graph (Ablation 1)', '5. ESM + Relaxed Graph + 29 Feats',
                           '6. ESM + Relaxed Graph + Physics', '7. ESM + Relaxed Graph + Evolutionary',
                           '8. Full Multimodal (All Local & Interface)', '10. Stacking Ensemble']
            step_df = gkf_df[gkf_df['Model'].isin(step_models)].copy()
            labels = ['ESM-2', '+Relaxed Graph', '+29 Feats', '+Physics', '+Evolutionary', '+Interface Deltas', 'Ensemble']
            r_steps = step_df['Pearson_r'].values[:len(labels)]

            bars = ax.bar(labels, r_steps, color='#34495e', width=0.55, edgecolor='black', linewidth=0.8)
            ax.set_ylabel('Pearson r (GroupKFold PDB)', fontsize=11, fontweight='bold')
            ax.set_title('Hierarchical Modality Integration Impact (Strict PDB GroupKFold)', fontsize=13, fontweight='bold')
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., h + 0.01, f"{h:.4f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
            ax.set_ylim(0.40, max(r_steps) + 0.06)
    fig8_path = os.path.join(OUT_FIG_DIR, "fig8_modality_ablation.png")
    fig.tight_layout()
    fig.savefig(fig8_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig8_path, "fig8_modality_ablation.png")

    # --------------------------------------------------------------------------
    # Fig 9: Fold Performance Stability
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(9, 5), dpi=300)
    if not df_scorecard.empty:
        gkf_df = df_scorecard[df_scorecard['Protocol'] == 'GroupKFold_PDB'].copy()
        r_means = gkf_df['Pearson_r'].values[:6]
        r_stds = gkf_df['Fold_Pearson_r_std'].values[:6] if 'Fold_Pearson_r_std' in gkf_df.columns else np.zeros_like(r_means)
        labels = [m.split('.')[1].strip().replace(' (Baseline D)', '').replace(' (Ablation 1)', '') for m in gkf_df['Model'].iloc[:6]]

        ax.errorbar(labels, r_means, yerr=r_stds, fmt='o', color='#2b5c8f', ecolor='#d9534f', elinewidth=2, capsize=5, markersize=8)
        ax.set_ylabel('Mean Outer Fold Pearson r ± SD', fontsize=11, fontweight='bold')
        ax.set_title('Fold Stability & Generalization Across 5 Disjoint PDB Splits', fontsize=13, fontweight='bold')
        ax.set_xticklabels(labels, rotation=25, ha='right', fontsize=9)
        ax.set_ylim(0.35, 0.65)
    fig9_path = os.path.join(OUT_FIG_DIR, "fig9_fold_stability.png")
    fig.tight_layout()
    fig.savefig(fig9_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig9_path, "fig9_fold_stability.png")

    # --------------------------------------------------------------------------
    # Fig 10: Error Sensitivity & Outlier Analysis
    # --------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    if not df_oof_gkf.empty:
        y_true = df_oof_gkf['Experimental_DeltaDeltaG'].values
        y_pred = df_oof_gkf['Pred_Full_Multimodal'].values if 'Pred_Full_Multimodal' in df_oof_gkf.columns else df_oof_gkf.iloc[:, 3].values
        resids = y_true - y_pred

        sns.histplot(resids, kde=True, ax=ax1, color='#2b5c8f', edgecolor='black', bins=35)
        ax1.axvline(0, color='red', linestyle='--', linewidth=1.5)
        ax1.set_xlabel('Residual: y_true - y_pred (kcal/mol)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Count', fontsize=11, fontweight='bold')
        ax1.set_title(f'Residual Distribution (Mean: {np.mean(resids):.3f}, SD: {np.std(resids):.3f})', fontsize=12, fontweight='bold')

        # Error by mutation type
        abs_err = np.abs(resids)
        percentiles = [50, 75, 90, 95, 99]
        p_vals = [np.percentile(abs_err, p) for p in percentiles]
        ax2.bar([f"{p}th" for p in percentiles], p_vals, color='#d9534f', edgecolor='black', width=0.55)
        ax2.set_xlabel('Percentile of Absolute Errors', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Absolute Error Threshold (kcal/mol)', fontsize=11, fontweight='bold')
        ax2.set_title('Extreme Outlier Error Quantiles', fontsize=12, fontweight='bold')
        for i, v in enumerate(p_vals):
            ax2.text(i, v + 0.05, f"{v:.2f}", ha='center', fontsize=10, fontweight='bold')
        ax2.set_ylim(0, max(p_vals) + 0.6)

    fig10_path = os.path.join(OUT_FIG_DIR, "fig10_error_analysis.png")
    fig.tight_layout()
    fig.savefig(fig10_path, dpi=300)
    plt.close(fig)
    copy_to_artifacts(fig10_path, "fig10_error_analysis.png")

    print(f"\nAll 10 publication figures successfully generated at 300 DPI and copied to {ARTIFACT_DIR}.\n")

if __name__ == '__main__':
    generate_all_figures()
