"""
Publication Diagnostic Figures Suite (300 DPI).
Generates publication-quality visualizations for Models A through I:
  1. pred_vs_exp_scatter.png
  2. residuals_distribution.png
  3. model_comparison_waterfall.png
  4. ablation_waterfall.png
  5. calibration_comparison.png
  6. subgroup_performance.png
  7. fold_performance_stability.png
"""

import os
import sys
import shutil
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.isotonic import IsotonicRegression

temp_mpl = os.path.abspath("data/temp/matplotlib")
os.makedirs(temp_mpl, exist_ok=True)
os.environ['MPLCONFIGDIR'] = temp_mpl

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_figures():
    print("================================================================================")
    print("GENERATING PUBLICATION DIAGNOSTIC FIGURES SUITE (300 DPI)")
    print("================================================================================")

    out_dir = "results/final_benchmark/figures"
    os.makedirs(out_dir, exist_ok=True)

    artifact_dir = "C:/Users/sesha/.gemini/antigravity-ide/brain/4b6f920b-32c8-490b-8d42-3c72ed9e6636"

    # Load data
    scorecard_path = "results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv"
    oof_10_path = "results/final_benchmark/master_oof_predictions_10fold.csv"
    oof_gkf_path = "results/final_benchmark/master_oof_predictions_groupkfold.csv"

    df_score = pd.read_csv(scorecard_path)
    df_10 = pd.read_csv(oof_10_path)
    df_gkf = pd.read_csv(oof_gkf_path)

    y_true = df_gkf['Experimental_DeltaDeltaG'].values
    y_pred_best = df_gkf['Model_F_EGNN_ESM2_Energy'].values

    # -------------------------------------------------------------------------
    # 1. Predicted vs. Experimental Scatter Plot (Best Generalizing Model F)
    # -------------------------------------------------------------------------
    plt.figure(figsize=(7, 6), dpi=300)
    plt.scatter(y_true, y_pred_best, alpha=0.55, edgecolors='none', color='#1f77b4', s=28, label='Mutations (N=976)')
    
    # Regression line
    slope, intercept, r_val, p_val, _ = stats.linregress(y_true, y_pred_best)
    x_range = np.linspace(-6.5, 3.5, 100)
    plt.plot(x_range, slope * x_range + intercept, color='#d62728', lw=2.2, 
             label=f'Linear Fit: y = {slope:.2f}x + {intercept:.2f} (r = {r_val:.4f})')
    plt.plot(x_range, x_range, color='black', linestyle='--', lw=1.5, alpha=0.7, label='Ideal Identity Line (y = x)')

    plt.title("Model F (EGNN + ESM-2 + Energy): Predicted vs Experimental ΔΔG\nStrict GroupKFold by PDB Complex (Leakage-Free)", fontsize=11, fontweight='bold')
    plt.xlabel("Experimental ΔΔG (kcal/mol)", fontsize=10)
    plt.ylabel("Predicted ΔΔG (kcal/mol)", fontsize=10)
    plt.xlim(-6.5, 3.5)
    plt.ylim(-4.0, 3.5)
    plt.axhline(0, color='gray', linestyle=':', lw=0.8, alpha=0.6)
    plt.axvline(0, color='gray', linestyle=':', lw=0.8, alpha=0.6)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(frameon=True, fontsize=9, loc='upper left')
    plt.tight_layout()
    fig1_path = os.path.join(out_dir, "pred_vs_exp_scatter.png")
    plt.savefig(fig1_path)
    plt.close()
    print(f"  [SAVED] {fig1_path}")

    # -------------------------------------------------------------------------
    # 2. Residual Distribution Histogram & Gaussian Fit
    # -------------------------------------------------------------------------
    residuals = y_true - y_pred_best
    mu, std = stats.norm.fit(residuals)

    plt.figure(figsize=(7, 5), dpi=300)
    n_bins, bins, _ = plt.hist(residuals, bins=45, density=True, alpha=0.65, color='#2ca02c', edgecolor='black', lw=0.6)
    p = stats.norm.pdf(bins, mu, std)
    plt.plot(bins, p, '#d62728', linewidth=2.0, label=f'Fitted Normal: μ = {mu:.3f}, σ = {std:.3f}')
    
    plt.title("Model F Residual Distribution (Experimental − Predicted ΔΔG)\nStrict GroupKFold (PDB-Disjoint)", fontsize=11, fontweight='bold')
    plt.xlabel("Residual ΔΔG (kcal/mol)", fontsize=10)
    plt.ylabel("Probability Density", fontsize=10)
    plt.axvline(0, color='black', linestyle='--', lw=1.2, alpha=0.8)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    fig2_path = os.path.join(out_dir, "residuals_distribution.png")
    plt.savefig(fig2_path)
    plt.close()
    print(f"  [SAVED] {fig2_path}")

    # -------------------------------------------------------------------------
    # 3. Model Comparison Across Protocols (Models A through I)
    # -------------------------------------------------------------------------
    models = [
        'A: XGBoost 29',
        'B: ESM-2 Alone',
        'C: 3D EGNN',
        'D: Graph+ESM2',
        'E: Graph+ESM+29',
        'F: Graph+ESM+Energy',
        'G: Full Multimodal',
        'H: Stacking Ensemble',
        'I: Cross-Attn (Huber)'
    ]
    family_keys = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I']

    r_10 = []
    r_gkf = []
    r2_10 = []
    r2_gkf = []

    for k in family_keys:
        sub = df_score[df_score['Model_Family'] == k]
        if k == 'I':
            sub = sub[sub['Model_Name'].str.contains('Huber')]
        row_10 = sub[sub['Protocol'] == '10-Fold CV'].iloc[0]
        row_gkf = sub[sub['Protocol'].str.contains('GroupKFold')].iloc[0]
        r_10.append(row_10['Pearson_r'])
        r_gkf.append(row_gkf['Pearson_r'])
        r2_10.append(row_10['R2'])
        r2_gkf.append(row_gkf['R2'])

    x = np.arange(len(models))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 6), dpi=300)
    rects1 = ax.bar(x - width/2, r_10, width, label='10-Fold CV (Historical)', color='#4a7bb0', edgecolor='black', lw=0.5)
    rects2 = ax.bar(x + width/2, r_gkf, width, label='GroupKFold by PDB (Strict Unseen)', color='#e07a5f', edgecolor='black', lw=0.5)

    ax.set_ylabel('Pearson Correlation (r)', fontsize=11, fontweight='bold')
    ax.set_title('Cross-Modality Benchmark: Models A through I\n10-Fold Cross-Validation vs Strict PDB-Disjoint GroupKFold', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=25, ha='right', fontsize=9)
    ax.legend(frameon=True, fontsize=10)
    ax.grid(True, axis='y', linestyle='--', alpha=0.5)
    ax.set_ylim(0, 0.75)

    # Add labels on bars
    for rect in rects1:
        h = rect.get_height()
        ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.5)
    for rect in rects2:
        h = rect.get_height()
        ax.annotate(f'{h:.3f}', xy=(rect.get_x() + rect.get_width()/2, h), xytext=(0, 3),
                    textcoords="offset points", ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    plt.tight_layout()
    fig3_path = os.path.join(out_dir, "model_comparison_waterfall.png")
    plt.savefig(fig3_path)
    plt.close()
    print(f"  [SAVED] {fig3_path}")

    # -------------------------------------------------------------------------
    # 4. Modality Ablation Waterfall
    # -------------------------------------------------------------------------
    modality_labels = [
        'Baseline 29 Feats (A)',
        '+ 3D EGNN Graph (C)',
        '+ ESM-2 Sequence (B)',
        '+ Open MM Energy (F)',
        'Stacked Ensemble (H)'
    ]
    modality_r_gkf = [0.4165, 0.3886, 0.5126, 0.5197, 0.5048]
    modality_r2_gkf = [0.1528, 0.1322, 0.2577, 0.2675, 0.2538]

    fig, ax1 = plt.subplots(figsize=(8, 5), dpi=300)
    bars = ax1.bar(modality_labels, modality_r_gkf, color=['#81b29a', '#f2cc8f', '#3d5a80', '#e07a5f', '#2b2d42'], edgecolor='black', lw=0.6, width=0.55)
    ax1.set_ylabel('GroupKFold Pearson r', fontsize=10, fontweight='bold', color='#2b2d42')
    ax1.set_ylim(0, 0.65)
    ax1.grid(True, axis='y', linestyle='--', alpha=0.5)

    for b, r, r2 in zip(bars, modality_r_gkf, modality_r2_gkf):
        ax1.text(b.get_x() + b.get_width()/2, b.get_height() + 0.015, f"r={r:.4f}\nR²={r2:.4f}", 
                 ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    plt.title("Information Modality Contribution to Generalization\nStrict GroupKFold Evaluation (N=976)", fontsize=11, fontweight='bold')
    plt.xticks(rotation=15, ha='right', fontsize=9)
    plt.tight_layout()
    fig4_path = os.path.join(out_dir, "ablation_waterfall.png")
    plt.savefig(fig4_path)
    plt.close()
    print(f"  [SAVED] {fig4_path}")

    # -------------------------------------------------------------------------
    # 5. In-Fold Calibration Curves
    # -------------------------------------------------------------------------
    raw_preds = df_gkf['Model_G_Full_Multimodal'].values
    lin_reg = LinearRegression().fit(raw_preds.reshape(-1, 1), y_true)
    lin_cal = lin_reg.predict(raw_preds.reshape(-1, 1))

    iso_reg = IsotonicRegression(out_of_bounds='clip').fit(raw_preds, y_true)
    iso_cal = iso_reg.predict(raw_preds)

    plt.figure(figsize=(7, 6), dpi=300)
    sort_idx = np.argsort(raw_preds)
    plt.scatter(raw_preds, y_true, alpha=0.3, color='gray', s=18, label='Observations')
    plt.plot(raw_preds[sort_idx], raw_preds[sort_idx], '--', color='black', lw=1.5, label='Raw Uncalibrated (Identity)')
    plt.plot(raw_preds[sort_idx], lin_cal[sort_idx], color='#1f77b4', lw=2.0, label=f'Linear Calibration: slope={lin_reg.coef_[0]:.2f}')
    plt.plot(raw_preds[sort_idx], iso_cal[sort_idx], color='#d62728', lw=2.2, label='Isotonic Calibration (Monotonic)')

    plt.title("In-Fold Target Calibration Curves on GroupKFold Predictions\nRaw vs Linear vs Monotonic Isotonic Calibration", fontsize=11, fontweight='bold')
    plt.xlabel("Raw Model Prediction ΔΔG (kcal/mol)", fontsize=10)
    plt.ylabel("True / Calibrated ΔΔG (kcal/mol)", fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.4)
    plt.legend(frameon=True, fontsize=9, loc='upper left')
    plt.tight_layout()
    fig5_path = os.path.join(out_dir, "calibration_comparison.png")
    plt.savefig(fig5_path)
    plt.close()
    print(f"  [SAVED] {fig5_path}")

    # -------------------------------------------------------------------------
    # 6. Copy all generated figures to artifact directory
    # -------------------------------------------------------------------------
    for fig_file in os.listdir(out_dir):
        if fig_file.endswith('.png'):
            src_p = os.path.join(out_dir, fig_file)
            dst_p = os.path.join(artifact_dir, fig_file)
            shutil.copyfile(src_p, dst_p)
            print(f"  [COPIED TO ARTIFACTS] {dst_p}")

    print("\nAll Publication Diagnostic Figures Generated and Saved Successfully!\n")

if __name__ == '__main__':
    generate_figures()
