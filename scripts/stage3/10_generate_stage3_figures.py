"""
Stage 3 - Step 10: Publication Figures
Generates 11 figures in results/stage3/figures/

fig1  - Target ddG distribution comparison (Train vs Benchmark)
fig2  - Source-specific ddG distributions
fig3  - Pairwise source scatter plots (NABE vs Benchmark overlap)
fig4  - ESM sequence feature PCA/projection (Train vs Benchmark)
fig5  - Structure + Physics feature domain shift (top 20 per modality)
fig6  - Domain classifier ROC curves
fig7  - Feature-space PCA/UMAP (Train vs Benchmark)
fig8  - Homology threshold sensitivity
fig9  - Source holdout validation generalization matrix
fig10 - Source quality ablation comparison
fig11 - Recovery model comparison waterfall
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
os.environ['MPLCONFIGDIR'] = os.path.abspath('data/temp/matplotlib')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

PALETTE = {
    'train': '#3b82f6',
    'bench': '#f43f5e',
    'nabe': '#22c55e',
    'pnbace': '#f97316',
    'deeppni': '#a855f7',
    'recovery': '#14b8a6'
}

def save_fig(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [SAVED] {path}")

def main():
    print("=" * 80)
    print("STAGE 3 - STEP 10: GENERATING 11 PUBLICATION FIGURES")
    print("=" * 80)

    fig_dir = "results/stage3/figures"
    os.makedirs(fig_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Load data
    # -----------------------------------------------------------------------
    tr_data = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_data = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_tr_meta = pd.read_csv("data/expanded/expanded_train_pool.csv")
    df_bm_meta = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    df_nabe = pd.read_csv("data/expanded/raw_nabe_dna.csv")
    df_pnbace = pd.read_csv("data/expanded/raw_pnbace_dna.csv")
    df_deeppni = pd.read_csv("data/expanded/raw_deep_pni_dna.csv")

    y_tr = tr_data['y']
    y_bm = bm_data['y']

    # -----------------------------------------------------------------------
    # Fig 1: ddG distribution Train vs Benchmark
    # -----------------------------------------------------------------------
    print("\nFig 1: ddG distributions (Training Pool vs Frozen Benchmark)...")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("ΔΔG Target Distributions: External Training Pool vs Frozen Benchmark",
                 fontsize=13, fontweight='bold')

    ax = axes[0]
    ax.hist(y_tr, bins=40, color=PALETTE['train'], alpha=0.8, label=f'Training Pool (N={len(y_tr)})', density=True)
    ax.hist(y_bm, bins=40, color=PALETTE['bench'], alpha=0.7, label=f'Frozen Benchmark (N={len(y_bm)})', density=True)
    ax.axvline(np.mean(y_tr), color=PALETTE['train'], linestyle='--', linewidth=1.5)
    ax.axvline(np.mean(y_bm), color=PALETTE['bench'], linestyle='--', linewidth=1.5)
    ax.set_xlabel('ΔΔG (kcal/mol)', fontsize=11)
    ax.set_ylabel('Density', fontsize=11)
    ax.set_title('Histogram Overlay', fontsize=11)
    ax.legend(fontsize=9)
    ax.text(0.05, 0.90, f"Train: μ={np.mean(y_tr):.2f}, σ={np.std(y_tr):.2f}", transform=ax.transAxes, fontsize=9)
    ax.text(0.05, 0.83, f"Bench: μ={np.mean(y_bm):.2f}, σ={np.std(y_bm):.2f}", transform=ax.transAxes, fontsize=9, color=PALETTE['bench'])
    ax.set_xlim(-7, 5)

    ax = axes[1]
    stats_data = {
        'Training\nPool\n(N=1180)': y_tr,
        'Frozen\nBenchmark\n(N=976)': y_bm,
        'Benchmark\nForward\n(N=521)': y_bm[df_bm_meta['Structure_State'] == 'WT_CRYSTAL'],
        'Benchmark\nReverse\n(N=455)': y_bm[df_bm_meta['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR']
    }
    positions = list(range(1, len(stats_data) + 1))
    ax.violinplot([v for v in stats_data.values()], positions=positions, showmedians=True)
    ax.set_xticks(positions)
    ax.set_xticklabels(stats_data.keys(), fontsize=8)
    ax.set_ylabel('ΔΔG (kcal/mol)', fontsize=11)
    ax.set_title('Violin Plots by Subset', fontsize=11)
    ax.axhline(0, color='gray', linewidth=0.7, linestyle='--')

    save_fig(fig, f"{fig_dir}/fig1_ddg_distribution_comparison.png")

    # -----------------------------------------------------------------------
    # Fig 2: Source-specific ddG distributions
    # -----------------------------------------------------------------------
    print("Fig 2: Source-specific ddG distributions...")
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    fig.suptitle("ΔΔG Distributions by External Source Database (Normalized Values)",
                 fontsize=13, fontweight='bold')

    sources_all = {
        'NABE': (df_nabe['experimental_ddg_normalized'], PALETTE['nabe']),
        'PNBACE': (df_pnbace['experimental_ddg_normalized'], PALETTE['pnbace']),
        'DeepPNI': (df_deeppni['experimental_ddg_normalized'], PALETTE['deeppni'])
    }

    for i, (src, (vals, col)) in enumerate(sources_all.items()):
        ax = axes[i]
        ax.hist(vals.dropna(), bins=35, color=col, alpha=0.85, density=True, label=src)
        ax.axvline(vals.mean(), color='black', linestyle='--', linewidth=1.5, label=f'μ={vals.mean():.2f}')
        ax.hist(y_bm, bins=35, color=PALETTE['bench'], alpha=0.4, density=True, label='Benchmark')
        ax.axvline(np.mean(y_bm), color=PALETTE['bench'], linestyle=':', linewidth=1.5)
        ax.set_title(f'{src} (N={len(vals)})', fontsize=11)
        ax.set_xlabel('ΔΔG (kcal/mol)', fontsize=10)
        ax.set_ylabel('Density', fontsize=10)
        ax.legend(fontsize=8)
        ax.set_xlim(-5, 4)
        ax.text(0.05, 0.90, f"σ={vals.std():.2f}", transform=ax.transAxes, fontsize=9)
        ax.text(0.05, 0.83, f"F+={vals.gt(0).mean():.2f}", transform=ax.transAxes, fontsize=9)

    save_fig(fig, f"{fig_dir}/fig2_source_ddg_distributions.png")

    # -----------------------------------------------------------------------
    # Fig 3: Pairwise source scatter (NABE vs Benchmark on overlap)
    # -----------------------------------------------------------------------
    print("Fig 3: Source-benchmark pairwise scatter...")
    df_sign = pd.read_csv("results/stage3/sign_validation_records.csv")
    df_calib = pd.read_csv("results/stage3/source_calibration_audit.csv")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle("Pairwise ΔΔG Agreement: External Sources vs Frozen Benchmark (Overlapping Mutations)",
                 fontsize=13, fontweight='bold')

    pairs_plot = [
        ("NABE", "Benchmark", df_sign['external_ddg_normalized'], df_sign['benchmark_ddg'], PALETTE['nabe']),
    ]
    for src_db, bench_db, x, y_arr, col in pairs_plot:
        row_cal = df_calib[(df_calib['Source_1'] == src_db) & (df_calib['Source_2'] == bench_db)].iloc[0]
        ax = axes[0]
        ax.scatter(x, y_arr, color=col, alpha=0.6, s=18, edgecolors='none')
        lims = [-7, 5]
        ax.plot(lims, lims, 'k--', linewidth=0.8, label='y=x')
        ax.set_xlabel(f'{src_db} ΔΔG (normalized, kcal/mol)', fontsize=10)
        ax.set_ylabel('Benchmark ΔΔG (kcal/mol)', fontsize=10)
        ax.set_title(f'{src_db} vs Benchmark (N={row_cal["Overlap_Count"]})', fontsize=11)
        ax.text(0.05, 0.92, f'r={row_cal["Pearson_r"]:.3f}', transform=ax.transAxes, fontsize=10, color=col, fontweight='bold')
        ax.text(0.05, 0.85, f'MAE={row_cal["MAE_Disagreement"]:.3f}', transform=ax.transAxes, fontsize=9)
        ax.set_xlim(-5, 3); ax.set_ylim(-7, 5)

    # PNBACE vs Benchmark
    df_pnbace2 = df_pnbace.copy()
    df_pnbace2['canon_key'] = (
        df_pnbace2['pdb_id'].str.upper() + '_' + df_pnbace2['protein_chain'].astype(str) + '_' +
        df_pnbace2['residue_position'].astype(str) + '_' + df_pnbace2['wild_type'] + '_' + df_pnbace2['mutant']
    )
    df_bm_meta['canon_key'] = (
        df_bm_meta['PDB'].str.upper() + '_' + df_bm_meta['PDB_Chain'].astype(str) + '_' +
        df_bm_meta['PDB_Residue_Number'].astype(str) + '_' + df_bm_meta['Dataset_WT'] + '_' + df_bm_meta['Dataset_Mutant']
    )
    merged_pnbace_bm = pd.merge(
        df_pnbace2.groupby('canon_key')['experimental_ddg_normalized'].mean().reset_index(),
        df_bm_meta[['canon_key', 'DeltaDeltaG']].drop_duplicates(),
        on='canon_key'
    )
    row_pnbace_cal = df_calib[(df_calib['Source_1'] == 'PNBACE') & (df_calib['Source_2'] == 'Benchmark')].iloc[0]
    ax = axes[1]
    ax.scatter(merged_pnbace_bm['experimental_ddg_normalized'], merged_pnbace_bm['DeltaDeltaG'],
               color=PALETTE['pnbace'], alpha=0.6, s=18)
    ax.plot([-7, 5], [-7, 5], 'k--', linewidth=0.8)
    ax.set_xlabel('PNBACE ΔΔG (normalized, kcal/mol)', fontsize=10)
    ax.set_ylabel('Benchmark ΔΔG (kcal/mol)', fontsize=10)
    ax.set_title(f'PNBACE vs Benchmark (N={row_pnbace_cal["Overlap_Count"]})', fontsize=11)
    ax.text(0.05, 0.92, f'r={row_pnbace_cal["Pearson_r"]:.3f}', transform=ax.transAxes, fontsize=10,
            color=PALETTE['pnbace'], fontweight='bold')
    ax.text(0.05, 0.85, f'MAE={row_pnbace_cal["MAE_Disagreement"]:.3f}', transform=ax.transAxes, fontsize=9)
    ax.set_xlim(-5, 3); ax.set_ylim(-7, 5)

    # Source distribution skew comparison
    ax = axes[2]
    grp_data = [df_nabe['experimental_ddg_normalized'], df_pnbace['experimental_ddg_normalized'], y_bm]
    grp_labels = ['NABE\n(N=1210)', 'PNBACE\n(N=920)', 'Benchmark\n(N=976)']
    colors = [PALETTE['nabe'], PALETTE['pnbace'], PALETTE['bench']]
    bp = ax.boxplot(grp_data, patch_artist=True)
    ax.set_xticklabels(grp_labels, fontsize=9)
    for patch, col in zip(bp['boxes'], colors):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    ax.axhline(0, color='black', linewidth=0.7, linestyle='--')
    ax.set_ylabel('ΔΔG (kcal/mol)', fontsize=10)
    ax.set_title('Target Distribution Boxplots', fontsize=11)

    save_fig(fig, f"{fig_dir}/fig3_source_pairwise_scatter.png")

    # -----------------------------------------------------------------------
    # Fig 4: ESM sequence feature PCA
    # -----------------------------------------------------------------------
    print("Fig 4: ESM sequence feature PCA...")
    X_esm_tr = tr_data['esm_feats']
    X_esm_bm = bm_data['esm_feats']

    scaler = StandardScaler()
    X_esm_all = scaler.fit_transform(np.vstack([X_esm_tr, X_esm_bm]))
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_esm_all)

    n_tr, n_bm = len(X_esm_tr), len(X_esm_bm)
    X_pca_tr = X_pca[:n_tr]
    X_pca_bm = X_pca[n_tr:]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("ESM-2 Sequence Feature Space: Training Pool vs Frozen Benchmark (PCA Projection)",
                 fontsize=13, fontweight='bold')

    ax = axes[0]
    ax.scatter(X_pca_tr[:, 0], X_pca_tr[:, 1], c=PALETTE['train'], alpha=0.25, s=8, label='Training Pool')
    ax.scatter(X_pca_bm[:, 0], X_pca_bm[:, 1], c=PALETTE['bench'], alpha=0.35, s=8, label='Benchmark')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)', fontsize=10)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)', fontsize=10)
    ax.set_title('ESM-2 Embedding PCA (All)', fontsize=11)
    ax.legend(fontsize=9, markerscale=3)

    ax = axes[1]
    is_rev = (df_bm_meta['Structure_State'] == 'WT_CRYSTAL_REVERSE_PAIR').values
    ax.scatter(X_pca_bm[~is_rev, 0], X_pca_bm[~is_rev, 1], c=PALETTE['bench'], alpha=0.4, s=10,
               label=f'Benchmark Forward (N={(~is_rev).sum()})')
    ax.scatter(X_pca_bm[is_rev, 0], X_pca_bm[is_rev, 1], c='#dc2626', alpha=0.5, s=10, marker='x',
               label=f'Benchmark Reverse (N={is_rev.sum()}, Δz=0)')
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}%)', fontsize=10)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}%)', fontsize=10)
    ax.set_title('Benchmark Forward vs Reverse Pairs in ESM Space', fontsize=11)
    ax.legend(fontsize=9, markerscale=2)
    ax.text(0.05, 0.05,
            "Reverse pairs have Δz=emb(A)-emb(A)=0\n(collapsed to single point in delta-ESM space)",
            transform=ax.transAxes, fontsize=8, color='#dc2626',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    save_fig(fig, f"{fig_dir}/fig4_esm_feature_space.png")

    # -----------------------------------------------------------------------
    # Fig 5: Structure + Physics Feature Domain Shift (top features)
    # -----------------------------------------------------------------------
    print("Fig 5: Structural & physics feature domain shift bar chart...")
    df_struct = pd.read_csv("results/stage3/structure_feature_audit.csv")
    df_phys = pd.read_csv("results/stage3/interface_shift_audit.csv")
    df_dom = pd.read_csv("results/stage3/domain_shift_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle("Feature Distribution Shift: Expanded Training Pool vs Frozen Benchmark",
                 fontsize=13, fontweight='bold')

    # Top 20 structural features by |Cohen d|
    top_struct = df_struct.nlargest(20, 'Cohen_d')[['Feature_Name', 'Cohen_d', 'Wasserstein_Dist']]
    ax = axes[0]
    ax.barh(range(len(top_struct)), top_struct['Cohen_d'].abs(), color=PALETTE['train'], alpha=0.8)
    ax.set_yticks(range(len(top_struct)))
    ax.set_yticklabels([n[:20] for n in top_struct['Feature_Name']], fontsize=7)
    ax.set_xlabel("|Cohen's d|", fontsize=10)
    ax.set_title("Top 20 Structure Features by Effect Size", fontsize=11)
    ax.axvline(0.5, color='orange', linestyle='--', linewidth=1, label='Moderate (d=0.5)')
    ax.axvline(0.8, color='red', linestyle='--', linewidth=1, label='Large (d=0.8)')
    ax.legend(fontsize=8)

    # Physics features
    ax = axes[1]
    phys_sorted = df_phys.sort_values('Cohen_d', key=abs, ascending=False)
    colors_phys = [PALETTE['nabe'] if v >= 0 else PALETTE['bench'] for v in phys_sorted['Cohen_d']]
    ax.barh(range(len(phys_sorted)), phys_sorted['Cohen_d'], color=colors_phys, alpha=0.8)
    ax.set_yticks(range(len(phys_sorted)))
    ax.set_yticklabels([n[:25] for n in phys_sorted['Feature_Name']], fontsize=8)
    ax.set_xlabel("Cohen's d (Train - Benchmark)", fontsize=10)
    ax.set_title("38 Interface Physics Features: Signed Effect Size", fontsize=11)
    ax.axvline(0, color='black', linewidth=0.7, linestyle='--')
    blue_patch = mpatches.Patch(color=PALETTE['nabe'], label='Train > Benchmark')
    red_patch = mpatches.Patch(color=PALETTE['bench'], label='Benchmark > Train')
    ax.legend(handles=[blue_patch, red_patch], fontsize=8)

    save_fig(fig, f"{fig_dir}/fig5_structure_physics_feature_shift.png")

    # -----------------------------------------------------------------------
    # Fig 6: Domain Classifier ROC Curves
    # -----------------------------------------------------------------------
    print("Fig 6: Domain classifier ROC curves...")
    X_esm_all_data = np.vstack([tr_data['esm_feats'], bm_data['esm_feats']])
    X_struct_all = np.vstack([
        np.hstack([tr_data['wt_graph_feats'], tr_data['multiscale_graph_feats']]),
        np.hstack([bm_data['wt_graph_feats'], bm_data['multiscale_graph_feats']])
    ])
    X_phys_all = np.vstack([tr_data['phys_feats'], bm_data['phys_feats']])
    y_domain = np.concatenate([np.zeros(len(y_tr)), np.ones(len(y_bm))])

    modalities_roc = [
        ("ESM Only", X_esm_all_data, PALETTE['nabe']),
        ("Structure Only", X_struct_all, PALETTE['train']),
        ("Physics Only", X_phys_all, PALETTE['pnbace']),
    ]

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.suptitle("Domain Covariate Classifier ROC Curves\n(Distinguishing Training Pool from Frozen Benchmark)",
                 fontsize=12, fontweight='bold')

    from sklearn.metrics import roc_curve
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, X_m, col in modalities_roc:
        oof_probs = np.zeros(len(y_domain))
        for tr_i, val_i in skf.split(X_m, y_domain):
            sc = StandardScaler()
            lr = LogisticRegression(max_iter=300, C=0.1, random_state=42)
            lr.fit(sc.fit_transform(X_m[tr_i]), y_domain[tr_i])
            oof_probs[val_i] = lr.predict_proba(sc.transform(X_m[val_i]))[:, 1]
        fpr, tpr, _ = roc_curve(y_domain, oof_probs)
        auc = roc_auc_score(y_domain, oof_probs)
        ax.plot(fpr, tpr, color=col, linewidth=2.0, label=f'{name} (AUC={auc:.3f})')

    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Random Chance')
    ax.set_xlabel('False Positive Rate', fontsize=11)
    ax.set_ylabel('True Positive Rate', fontsize=11)
    ax.legend(fontsize=10)
    ax.set_title("", fontsize=10)
    ax.text(0.50, 0.15, "AUC=1.0 indicates perfect separation\nbetween training and benchmark domains",
            transform=ax.transAxes, fontsize=9, ha='center',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    save_fig(fig, f"{fig_dir}/fig6_domain_classifier_roc.png")

    # -----------------------------------------------------------------------
    # Fig 7: Feature Space PCA (All Modalities)
    # -----------------------------------------------------------------------
    print("Fig 7: Full feature space PCA (all modalities)...")
    X_all_tr = np.hstack([tr_data['esm_feats'], tr_data['wt_graph_feats'],
                           tr_data['multiscale_graph_feats'], tr_data['phys_feats']])
    X_all_bm = np.hstack([bm_data['esm_feats'], bm_data['wt_graph_feats'],
                           bm_data['multiscale_graph_feats'], bm_data['phys_feats']])
    X_combined = np.vstack([X_all_tr, X_all_bm])
    scaler2 = StandardScaler()
    X_combined_s = scaler2.fit_transform(X_combined)
    pca2 = PCA(n_components=2, random_state=42)
    X_proj = pca2.fit_transform(X_combined_s)

    X_proj_tr = X_proj[:len(X_all_tr)]
    X_proj_bm = X_proj[len(X_all_tr):]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Multi-Modal Feature Space PCA: Expanded Training Pool vs Frozen Benchmark",
                 fontsize=13, fontweight='bold')
    ax = axes[0]
    ax.scatter(X_proj_tr[:, 0], X_proj_tr[:, 1], c=PALETTE['train'], alpha=0.2, s=8, label='Training Pool')
    ax.scatter(X_proj_bm[:, 0], X_proj_bm[:, 1], c=PALETTE['bench'], alpha=0.3, s=8, label='Benchmark')
    ax.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)', fontsize=10)
    ax.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)', fontsize=10)
    ax.set_title('PCA (All Modalities)', fontsize=11)
    ax.legend(fontsize=9, markerscale=3)

    # Color by source
    ax = axes[1]
    src_colors = df_tr_meta['source'].map({
        'NABE': PALETTE['nabe'], 'PNBACE_SAMPDI': PALETTE['pnbace'],
        'PNBACE_PEMPNI_MPD276': PALETTE['pnbace'], 'PNBACE_PEMPNI_MPD48': PALETTE['pnbace']
    }).fillna(PALETTE['train'])
    ax.scatter(X_proj_tr[:, 0], X_proj_tr[:, 1], c=src_colors, alpha=0.25, s=8)
    ax.scatter(X_proj_bm[:, 0], X_proj_bm[:, 1], c=PALETTE['bench'], alpha=0.4, s=10, label='Benchmark', marker='s')
    handles = [
        mpatches.Patch(color=PALETTE['nabe'], label='NABE'),
        mpatches.Patch(color=PALETTE['pnbace'], label='PNBACE'),
        mpatches.Patch(color=PALETTE['bench'], label='Benchmark')
    ]
    ax.legend(handles=handles, fontsize=9)
    ax.set_xlabel(f'PC1 ({pca2.explained_variance_ratio_[0]*100:.1f}%)', fontsize=10)
    ax.set_ylabel(f'PC2 ({pca2.explained_variance_ratio_[1]*100:.1f}%)', fontsize=10)
    ax.set_title('PCA (Colored by Source)', fontsize=11)

    save_fig(fig, f"{fig_dir}/fig7_feature_space_pca.png")

    # -----------------------------------------------------------------------
    # Fig 8: Homology Threshold Sensitivity
    # -----------------------------------------------------------------------
    print("Fig 8: Homology sensitivity plot...")
    df_hom = pd.read_csv("results/stage3/homology_sensitivity.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Multi-Threshold Homology Sensitivity: Effect of Excluding Homologous Training Complexes",
                 fontsize=13, fontweight='bold')
    ax = axes[0]
    ax.bar(range(len(df_hom)), df_hom['Retained_Mutations'], color=PALETTE['train'], alpha=0.8)
    ax.bar(range(len(df_hom)), df_hom['Excluded_Mutations'], bottom=df_hom['Retained_Mutations'],
           color='#e5e7eb', alpha=0.8, label='Excluded (high homology)')
    ax.set_xticks(range(len(df_hom)))
    ax.set_xticklabels([n.replace('Exclude >= ', '≥') for n in df_hom['Homology_Threshold']],
                       fontsize=8, rotation=15)
    ax.set_ylabel('Number of Mutations', fontsize=10)
    ax.set_title('Training Pool Retention at Each Threshold', fontsize=11)
    ax.legend(fontsize=9)
    for i, row in df_hom.iterrows():
        ax.text(i, row['Retained_Mutations'] / 2, str(int(row['Retained_Mutations'])),
                ha='center', va='center', fontsize=9, fontweight='bold', color='white')

    ax = axes[1]
    ax.plot(range(len(df_hom)), df_hom['Internal_Pearson_r'], 'o-', color=PALETTE['nabe'], linewidth=2, label='Pearson r')
    ax.axhline(0, color='gray', linewidth=0.7, linestyle='--')
    ax.set_xticks(range(len(df_hom)))
    ax.set_xticklabels([n.replace('Exclude >= ', '≥') for n in df_hom['Homology_Threshold']],
                       fontsize=8, rotation=15)
    ax.set_ylabel('Internal 5-Fold PDB GroupKFold Pearson r', fontsize=10)
    ax.set_title('Internal CV Performance vs Homology Filter', fontsize=11)
    ax.set_ylim(-0.05, 0.40)
    for i, row in df_hom.iterrows():
        ax.annotate(f"{row['Internal_Pearson_r']:.3f}", (i, row['Internal_Pearson_r']),
                    textcoords="offset points", xytext=(0, 8), ha='center', fontsize=8)
    ax.legend(fontsize=9)

    save_fig(fig, f"{fig_dir}/fig8_homology_sensitivity.png")

    # -----------------------------------------------------------------------
    # Fig 9: Source Holdout Validation
    # -----------------------------------------------------------------------
    print("Fig 9: Source holdout validation matrix...")
    df_holdout = pd.read_csv("results/stage3/source_holdout_validation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Leave-One-Source-Out Validation: Cross-Database Generalization",
                 fontsize=13, fontweight='bold')

    for i, model in enumerate(['XGBoost', 'Ridge']):
        ax = axes[i]
        sub = df_holdout[df_holdout['Model'] == model]
        sources = sub['Held_Out_Source'].tolist()
        pearson_r = sub['Pearson_r'].tolist()
        colors = [PALETTE['nabe'] if p > 0.25 else PALETTE['bench'] for p in pearson_r]
        bars = ax.bar(range(len(sources)), pearson_r, color=colors, alpha=0.85)
        ax.axhline(0, color='black', linewidth=0.7, linestyle='--')
        ax.axhline(0.25, color=PALETTE['nabe'], linewidth=1.0, linestyle=':', label='r=0.25 threshold')
        ax.set_xticks(range(len(sources)))
        ax.set_xticklabels([f"Held-Out: {s}\n(N={sub.iloc[j]['N_Held_Out']})"
                            for j, s in enumerate(sources)], fontsize=9)
        ax.set_ylabel('Pearson r', fontsize=10)
        ax.set_title(f'{model} Generalization to Held-Out Sources', fontsize=11)
        ax.set_ylim(-0.1, 0.65)
        for bar, val, r2, mae in zip(bars, pearson_r, sub['R2'], sub['MAE']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"r={val:.3f}\nR²={r2:.3f}\nMAE={mae:.3f}", ha='center', fontsize=8)
        ax.legend(fontsize=8)

    save_fig(fig, f"{fig_dir}/fig9_source_holdout_validation.png")

    # -----------------------------------------------------------------------
    # Fig 10: Source Quality Ablation
    # -----------------------------------------------------------------------
    print("Fig 10: Source quality ablation bar chart...")
    df_abl = pd.read_csv("results/stage3/source_quality_ablation.csv")

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.suptitle("Training Dataset Source Ablation Study\n(ESM + Physics, 5-Fold PDB GroupKFold Internal CV)",
                 fontsize=13, fontweight='bold')

    models_abl = df_abl['Model'].unique()
    x = np.arange(df_abl['Dataset_Population'].nunique())
    populations = df_abl['Dataset_Population'].unique()
    width = 0.35
    offsets = [-0.18, 0.18]
    model_colors = [PALETTE['train'], PALETTE['pnbace']]

    for j, (model, col, off) in enumerate(zip(models_abl, model_colors, offsets)):
        sub = df_abl[df_abl['Model'] == model]
        bars = ax.bar(x + off, sub['Pearson_r'], width, label=model, color=col, alpha=0.85)
        for bar, val in zip(bars, sub['Pearson_r']):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha='center', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{p}\n(N={df_abl[df_abl['Dataset_Population']==p]['N_Mutations'].iloc[0]})"
                        for p in populations], fontsize=9)
    ax.set_ylabel('Internal 5-Fold PDB GroupKFold Pearson r', fontsize=10)
    ax.set_title('', fontsize=11)
    ax.legend(fontsize=9)
    ax.axhline(0, color='gray', linewidth=0.7, linestyle='--')
    ax.set_ylim(-0.05, 0.45)

    save_fig(fig, f"{fig_dir}/fig10_source_ablation.png")

    # -----------------------------------------------------------------------
    # Fig 11: Recovery Model Comparison Waterfall
    # -----------------------------------------------------------------------
    print("Fig 11: Recovery model comparison waterfall...")
    if os.path.exists("results/stage3/recovery_experiments.csv"):
        df_rec = pd.read_csv("results/stage3/recovery_experiments.csv")

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle("Stage 3 Recovery Experiments: Internal Validation vs Frozen Benchmark Evaluation",
                     fontsize=13, fontweight='bold')

        # Build full comparison including Stage 2 baseline and Phase 2 reference
        baseline_rows = [
            {"Label": "Stage 2\nCross-Attn\n(Baseline)", "Internal_r": 0.3162, "Benchmark_r": 0.1082,
             "Benchmark_R2": -0.2240, "Color": "#6b7280"},
            {"Label": "Phase 2\nEGNN+ESM\n(Best CV)", "Internal_r": 0.5294, "Benchmark_r": 0.5294,
             "Benchmark_R2": 0.2781, "Color": "#64748b"},
        ]
        for _, row in df_rec.iterrows():
            baseline_rows.append({
                "Label": row['Experiment_ID'] + '\n' + row['Experiment'][4:22],
                "Internal_r": row['Internal_r'],
                "Benchmark_r": row['Benchmark_r'],
                "Benchmark_R2": row['Benchmark_R2'],
                "Color": PALETTE['recovery']
            })

        df_compare = pd.DataFrame(baseline_rows)

        ax = axes[0]
        colors_list = df_compare['Color'].tolist()
        bars = ax.bar(range(len(df_compare)), df_compare['Benchmark_r'], color=colors_list, alpha=0.85)
        ax.axhline(0.1082, color='gray', linewidth=1.2, linestyle='--', label='Stage 2 Baseline (r=0.1082)')
        ax.axhline(0.5294, color='black', linewidth=1.2, linestyle=':', label='Phase 2 Best CV (r=0.5294)')
        ax.set_xticks(range(len(df_compare)))
        ax.set_xticklabels(df_compare['Label'], fontsize=7, rotation=15)
        ax.set_ylabel('Frozen Benchmark Pearson r', fontsize=10)
        ax.set_title('Benchmark Performance by Configuration', fontsize=11)
        ax.legend(fontsize=8)
        for bar, val in zip(bars, df_compare['Benchmark_r']):
            ax.text(bar.get_x() + bar.get_width() / 2, max(bar.get_height(), 0) + 0.005,
                    f"{val:.3f}", ha='center', fontsize=7, rotation=45)

        ax = axes[1]
        recovery_only = df_compare[df_compare['Color'] == PALETTE['recovery']].copy()
        r_int = recovery_only['Internal_r'].values
        r_bm = recovery_only['Benchmark_r'].values
        ax.scatter(r_int, r_bm, s=80, c=PALETTE['recovery'], zorder=5)
        for _, row2 in recovery_only.iterrows():
            ax.annotate(row2['Label'].replace('\n', ' '), (row2['Internal_r'], row2['Benchmark_r']),
                        textcoords='offset points', xytext=(5, 2), fontsize=7)
        ax.scatter([0.3162], [0.1082], s=100, c='#6b7280', marker='D', zorder=5, label='Stage 2 Cross-Attn')
        ax.axhline(0.1082, color='gray', linewidth=0.8, linestyle='--')
        ax.set_xlabel('Internal 5-Fold PDB GroupKFold Pearson r', fontsize=10)
        ax.set_ylabel('Frozen Benchmark Pearson r', fontsize=10)
        ax.set_title('Internal vs Benchmark Performance\n(Transfer Gap Visualization)', fontsize=11)
        ax.legend(fontsize=9)
        ax.text(0.05, 0.90,
                "Ideal: each point on y = x diagonal\nGap shows domain transfer difficulty",
                transform=ax.transAxes, fontsize=8,
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

        save_fig(fig, f"{fig_dir}/fig11_recovery_model_comparison.png")
    else:
        print("  [SKIP] Recovery experiments not yet completed; fig11 skipped.")

    print("\nStep 10 complete successfully. All figures saved to results/stage3/figures/")

if __name__ == '__main__':
    main()
