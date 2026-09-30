"""
Stage 16 - Step 04: Visualize Outlier Filters and Population Distributions
==========================================================================
Per Stage 16 Requirement 16:
  Generates publication-quality diagnostic plots distinguishing Retained,
  Borderline, Suspicious, and Excluded mutations:
    1. 01_ddg_distributions_retained_vs_excluded.png
    2. 02_dominant_cluster_and_density.png
    3. 03_feature_space_isolation.png
    4. 04_source_and_assay_distributions.png
    5. 05_protein_vs_dna_distributions.png

Outputs:
  results/stage16/figures/*.png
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


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 04: VISUALIZE OUTLIER FILTERS AND DISTRIBUTIONS")
    print("=" * 80)

    fig_dir = "results/stage16/figures"
    os.makedirs(fig_dir, exist_ok=True)

    df_audit = pd.read_csv("results/stage16/stage16_outlier_audit.csv")

    colors = {
        'NORMAL': '#2ca02c',
        'BORDERLINE': '#ff7f0e',
        'SUSPICIOUS': '#9467bd',
        'EXTREME_ISOLATED': '#d62728'
    }

    # 1. Plot 1: ΔΔG Distributions (Full vs Filtered vs Excluded)
    fig, ax = plt.subplots(figsize=(9, 5))
    bins = np.linspace(-4, 7, 50)
    
    ret = df_audit[df_audit['exclusion_decision'] == 'RETAIN']['normalized_ddg']
    exc = df_audit[df_audit['exclusion_decision'] == 'EXCLUDE']['normalized_ddg']

    ax.hist(ret, bins=bins, color='#2b5c8f', alpha=0.7, label=f'Retained (N={len(ret)})', edgecolor='black', linewidth=0.5)
    if len(exc) > 0:
        ax.hist(exc, bins=bins, color='#d62728', alpha=0.9, label=f'Excluded (N={len(exc)})', edgecolor='black', linewidth=1.0)

    ax.set_title("Stage 16: ΔΔG Target Distribution (Retained vs Excluded)", fontsize=13, fontweight='bold')
    ax.set_xlabel("Normalized ΔΔG (kcal/mol)", fontsize=11)
    ax.set_ylabel("Mutation Count", fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig1_path = os.path.join(fig_dir, "01_ddg_distributions_retained_vs_excluded.png")
    fig.savefig(fig1_path, dpi=300)
    plt.close(fig)

    # 2. Plot 2: Dominant Cluster, Robust-Z, and IQR Bounds
    fig, ax = plt.subplots(figsize=(10, 5))
    for status, grp in df_audit.groupby('outlier_status'):
        ax.scatter(grp['normalized_ddg'], grp['robust_z'], c=colors.get(status, 'gray'),
                   label=f"{status} (N={len(grp)})", alpha=0.7, edgecolors='none', s=25)

    ax.axhline(2.5, color='orange', linestyle='--', linewidth=1.2, label='Robust-z = 2.5')
    ax.axhline(4.0, color='red', linestyle='--', linewidth=1.2, label='Robust-z = 4.0')
    ax.set_title("Stage 16: Robust z-score vs Normalized ΔΔG", fontsize=13, fontweight='bold')
    ax.set_xlabel("Normalized ΔΔG (kcal/mol)", fontsize=11)
    ax.set_ylabel("Robust z-score", fontsize=11)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig2_path = os.path.join(fig_dir, "02_dominant_cluster_and_density.png")
    fig.savefig(fig2_path, dpi=300)
    plt.close(fig)

    # 3. Plot 3: Feature-Space Isolation (Mahalanobis Distance vs Robust-Z)
    fig, ax = plt.subplots(figsize=(10, 5))
    for status, grp in df_audit.groupby('outlier_status'):
        ax.scatter(grp['mahalanobis_distance'], grp['outlier_evidence_score'],
                   c=colors.get(status, 'gray'), label=f"{status} (N={len(grp)})",
                   alpha=0.7, edgecolors='none', s=25)

    ax.axhline(0.65, color='red', linestyle=':', label='Exclusion Evidence Threshold')
    ax.set_title("Stage 16: Outlier Evidence Score vs Mahalanobis Feature Distance", fontsize=13, fontweight='bold')
    ax.set_xlabel("Robust Mahalanobis Feature Distance", fontsize=11)
    ax.set_ylabel("Integrated Outlier Evidence Score", fontsize=11)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig3_path = os.path.join(fig_dir, "03_feature_space_isolation.png")
    fig.savefig(fig3_path, dpi=300)
    plt.close(fig)

    # 4. Plot 4: Source-Wise Distribution
    fig, ax = plt.subplots(figsize=(11, 5))
    sources = df_audit['source'].value_counts().index[:6]
    data_by_src = [df_audit[df_audit['source'] == s]['normalized_ddg'].values for s in sources]
    ax.boxplot(data_by_src, tick_labels=[s.replace('+', '\n+') for s in sources], patch_artist=True,
               boxprops=dict(facecolor='#8da0cb', alpha=0.7))
    ax.set_title("Stage 16: ΔΔG Distribution across Dominant Literature Sources", fontsize=13, fontweight='bold')
    ax.set_ylabel("Normalized ΔΔG (kcal/mol)", fontsize=11)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig4_path = os.path.join(fig_dir, "04_source_and_assay_distributions.png")
    fig.savefig(fig4_path, dpi=300)
    plt.close(fig)

    # 5. Plot 5: Protein vs DNA Partner Stratification
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, ptype in enumerate(['protein', 'dna']):
        sub = df_audit[df_audit['mutation_type'] == ptype]
        sub_ret = sub[sub['exclusion_decision'] == 'RETAIN']['normalized_ddg']
        sub_exc = sub[sub['exclusion_decision'] == 'EXCLUDE']['normalized_ddg']
        
        axes[i].hist(sub_ret, bins=bins, color='#4575b4', alpha=0.7, label=f'Retained (N={len(sub_ret)})', edgecolor='black', linewidth=0.5)
        if len(sub_exc) > 0:
            axes[i].hist(sub_exc, bins=bins, color='#d73027', alpha=0.9, label=f'Excluded (N={len(sub_exc)})', edgecolor='black', linewidth=1.0)
            
        axes[i].set_title(f"{ptype.upper()} Mutations (Total N={len(sub)})", fontsize=12, fontweight='bold')
        axes[i].set_xlabel("Normalized ΔΔG (kcal/mol)", fontsize=10)
        axes[i].set_ylabel("Count", fontsize=10)
        axes[i].legend(fontsize=9)
        axes[i].grid(alpha=0.3)

    fig.suptitle("Stage 16: Stratified ΔΔG Distributions by Partner Type", fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig5_path = os.path.join(fig_dir, "05_protein_vs_dna_distributions.png")
    fig.savefig(fig5_path, dpi=300)
    plt.close(fig)

    print(f"Successfully generated 5 publication figures in {fig_dir}:")
    print(f"  - {fig1_path}")
    print(f"  - {fig2_path}")
    print(f"  - {fig3_path}")
    print(f"  - {fig4_path}")
    print(f"  - {fig5_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
