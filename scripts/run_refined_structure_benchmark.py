"""
Comprehensive Refined Benchmark & Multi-Modal Ablation Suite.

Executes all core evaluations and ablations across frozen benchmark protocols:
1. Strict 5-Fold GroupKFold by PDB Complex (Primary Benchmark)
2. 10-Fold Cross-Validation (Historical Comparability)
3. 5-Fold Sequence Cluster GroupKFold (Homology Isolation)

Evaluates:
- Ablation 1: Unrelaxed Structure vs Relaxed Structure (Phase 3 & Phase 13 - Main Question)
- Ablation 2: Spatial Radial Cutoff (5A vs 10A vs 15A vs 20A vs Multi-Scale Concat)
- Ablation 3: Interface-Only vs Whole-Box Features (Phase 5)
- Complete Modality Hierarchy (Models 1 to 10)
- Paired statistical tests (t-test, Wilcoxon) and bootstrap 95% CIs
- Stacking Ensemble Meta-Learner trained strictly on in-fold training predictions

Updates:
- results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv
- results/final_benchmark/master_oof_predictions_groupkfold.csv
- results/final_benchmark/master_oof_predictions_10fold.csv
- results/final_benchmark/relaxation_ablation_comparison.csv
- results/final_benchmark/radius_ablation_comparison.csv
- results/final_benchmark/interface_ablation_comparison.csv
- results/final_benchmark/statistical_significance_tests.csv
"""

import os
import sys
import math
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import KFold, GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
import xgboost as xgb
import torch

sys.stdout.reconfigure(line_buffering=True)
torch.manual_seed(42)
np.random.seed(42)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def compute_metrics(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    n = len(y_true)
    sse = np.sum((y_true - y_pred) ** 2)
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - sse / max(1e-6, sst)
    r, p_val = stats.pearsonr(y_true, y_pred)
    rho, _ = stats.spearmanr(y_true, y_pred)
    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    return {
        'N': n,
        'Pearson_r': round(float(r), 4),
        'Spearman_rho': round(float(rho), 4),
        'MAE': round(float(mae), 4),
        'RMSE': round(float(rmse), 4),
        'R2': round(float(r2), 4),
        'p_val': p_val
    }

def bootstrap_ci(y_true, y_pred, n_bootstraps=1000, alpha=0.05):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    n = len(y_true)
    r_list, r2_list, mae_list = [], [], []

    for _ in range(n_bootstraps):
        idx = np.random.choice(n, size=n, replace=True)
        yt_b = y_true[idx]
        yp_b = y_pred[idx]
        if np.std(yt_b) < 1e-6 or np.std(yp_b) < 1e-6:
            continue
        r, _ = stats.pearsonr(yt_b, yp_b)
        sse = np.sum((yt_b - yp_b) ** 2)
        sst = np.sum((yt_b - np.mean(yt_b)) ** 2)
        r2 = 1.0 - sse / max(1e-6, sst)
        mae = np.mean(np.abs(yt_b - yp_b))
        r_list.append(r)
        r2_list.append(r2)
        mae_list.append(mae)

    low_p = alpha / 2.0 * 100
    high_p = (1.0 - alpha / 2.0) * 100
    r_ci = (np.percentile(r_list, low_p), np.percentile(r_list, high_p))
    r2_ci = (np.percentile(r2_list, low_p), np.percentile(r2_list, high_p))
    mae_ci = (np.percentile(mae_list, low_p), np.percentile(mae_list, high_p))

    return {
        'Pearson_r_CI': f"[{r_ci[0]:.4f}, {r_ci[1]:.4f}]",
        'R2_CI': f"[{r2_ci[0]:.4f}, {r2_ci[1]:.4f}]",
        'MAE_CI': f"[{mae_ci[0]:.4f}, {mae_ci[1]:.4f}]"
    }

def train_eval_xgboost_cv(X, y, splits):
    oof_preds = np.zeros_like(y, dtype=float)
    fold_records = []

    for fold_idx, (train_idx, val_idx) in enumerate(splits):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train_idx])
        X_val = scaler.transform(X[val_idx])

        reg = xgb.XGBRegressor(
            n_estimators=120,
            learning_rate=0.04,
            max_depth=4,
            subsample=0.8,
            colsample_bytree=0.7,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        reg.fit(X_tr, y[train_idx])
        val_preds = reg.predict(X_val)
        oof_preds[val_idx] = val_preds

        f_metrics = compute_metrics(y[val_idx], val_preds)
        fold_records.append(f_metrics)

    overall = compute_metrics(y, oof_preds)
    ci = bootstrap_ci(y, oof_preds)
    overall.update(ci)

    fold_r = [f['Pearson_r'] for f in fold_records]
    fold_r2 = [f['R2'] for f in fold_records]
    overall['Fold_Pearson_r_std'] = round(float(np.std(fold_r)), 4)
    overall['Fold_R2_std'] = round(float(np.std(fold_r2)), 4)

    return oof_preds, overall

def train_stacking_ensemble(model_oof_dict, y, splits):
    """
    Trains stacking meta-learner using strictly in-fold training predictions.
    """
    model_names = list(model_oof_dict.keys())
    oof_matrix = np.column_stack([model_oof_dict[m] for m in model_names])
    ensemble_oof = np.zeros_like(y, dtype=float)

    for train_idx, val_idx in splits:
        # In-fold meta-learner fit on training folds only
        meta = Ridge(alpha=10.0, positive=True)
        meta.fit(oof_matrix[train_idx], y[train_idx])
        val_preds = meta.predict(oof_matrix[val_idx])
        ensemble_oof[val_idx] = val_preds

    overall = compute_metrics(y, ensemble_oof)
    ci = bootstrap_ci(y, ensemble_oof)
    overall.update(ci)
    return ensemble_oof, overall

def load_all_features():
    print("Loading all feature matrices and representations...")

    map_csv = "data/processed/mutation_structure_mapping_v2.csv"
    df_map = pd.read_csv(map_csv)
    y = df_map['DeltaDeltaG'].values.astype(float)
    entry_ids = df_map['Entry_ID'].tolist()
    pdbs = df_map['PDB'].values

    # 1. ESM-2
    esm_npz = np.load("data/processed/esm_embeddings.npz")
    X_esm = np.array([esm_npz[eid] for eid in entry_ids], dtype=float)
    print(f"  ESM-2 embeddings loaded: {X_esm.shape}")

    # 2A. Unrelaxed Graph
    unrel_npz = np.load("results/final_benchmark/multiscale_graph_embeddings.npz")
    X_unrel_graph = unrel_npz['z_multiscale']  # 384 dim
    print(f"  Unrelaxed graph embeddings loaded: {X_unrel_graph.shape}")

    # 2B. Relaxed Graph
    rel_npz = np.load("results/final_benchmark/multiscale_graph_embeddings_relaxed.npz")
    X_rel_graph = rel_npz['z_multiscale']  # 448 dim
    z_rel_5 = rel_npz['z_delta_5A']
    z_rel_10 = rel_npz['z_delta_10A']
    z_rel_15 = rel_npz['z_delta_15A']
    z_rel_20 = rel_npz['z_delta_20A']
    print(f"  Relaxed graph embeddings loaded: {X_rel_graph.shape}")

    # 3. 29 Tabular Features
    df_tab = pd.read_csv("data/processed/pda_mutpred_feature_matrix.csv")
    from src.preprocessing.multimodal_data_loader import TABULAR_FEATURE_COLS
    X_tab29 = df_tab[TABULAR_FEATURE_COLS].fillna(0).values.astype(float)
    print(f"  29 Tabular features loaded: {X_tab29.shape}")

    # 4. Physics Features
    phys_df = pd.read_csv("data/processed/physics_features.csv")
    phys_cols = ['Delta_Coulomb_Elec', 'Delta_vdW_LennardJones', 'WT_SASA', 'Delta_SASA', 'Delta_Res_DNA_Affinity', 'Total_MM_Energy_Delta']
    X_physics = phys_df[phys_cols].fillna(0).values.astype(float)
    print(f"  Physics features loaded: {X_physics.shape}")

    # 5. Evolutionary Features
    evo_df = pd.read_csv("data/processed/evolutionary_features.csv")
    evo_cols = [c for c in evo_df.columns if c != 'Entry_ID']
    X_evo = evo_df[evo_cols].fillna(0).values.astype(float)
    print(f"  Evolutionary features loaded: {X_evo.shape}")

    # 6. Multi-Scale & Interface Deltas
    iface_df = pd.read_csv("data/processed/multiscale_interface_features.csv")
    iface_cols = [c for c in iface_df.columns if c not in ['Entry_ID', 'PDB']]
    X_iface = iface_df[iface_cols].fillna(0).values.astype(float)
    print(f"  Interface & multi-scale features loaded: {X_iface.shape}")

    # Decoupled subsets
    iface_only_cols = [c for c in iface_cols if c.startswith('iface_')]
    X_iface_only = iface_df[iface_only_cols].fillna(0).values.astype(float)
    whole_box_cols = [c for c in iface_cols if c.startswith('delta_')]
    X_whole_box = iface_df[whole_box_cols].fillna(0).values.astype(float)

    # 7. Pretrained RNA Embeddings
    X_rna = np.load("results/final_benchmark/pretrained_rna_benchmark_embeddings.npy")
    print(f"  Pretrained RNA embeddings loaded: {X_rna.shape}")

    # Splits
    gkf_frozen = pd.read_csv("results/frozen_baseline/frozen_baseline_predictions_groupkfold.csv")
    fold_gkf = gkf_frozen['Fold'].values if 'Fold' in gkf_frozen.columns else None
    cv10_frozen = pd.read_csv("results/frozen_baseline/frozen_baseline_predictions_10fold.csv")
    fold_cv10 = cv10_frozen['Fold'].values if 'Fold' in cv10_frozen.columns else None

    # Reconstruct exact GroupKFold splits
    if fold_gkf is not None:
        unique_folds = sorted(list(set(fold_gkf)))
        splits_gkf = [(np.where(fold_gkf != f)[0], np.where(fold_gkf == f)[0]) for f in unique_folds]
    else:
        gkf = GroupKFold(n_splits=5)
        splits_gkf = list(gkf.split(X_esm, y, groups=pdbs))

    if fold_cv10 is not None:
        unique_folds10 = sorted(list(set(fold_cv10)))
        splits_10f = [(np.where(fold_cv10 != f)[0], np.where(fold_cv10 == f)[0]) for f in unique_folds10]
    else:
        kf = KFold(n_splits=10, shuffle=True, random_state=42)
        splits_10f = list(kf.split(X_esm, y))

    # Sequence clusters
    seq_clust = pd.read_csv("data/processed/pdb_sequence_clusters.csv")
    pdb_to_clust = dict(zip(seq_clust['PDB'], seq_clust['Cluster_ID']))
    clusters = [pdb_to_clust.get(p, p) for p in pdbs]
    gkf_seq = GroupKFold(n_splits=5)
    splits_seq = list(gkf_seq.split(X_esm, y, groups=clusters))

    feature_pack = {
        'y': y,
        'entry_ids': entry_ids,
        'pdbs': pdbs,
        'splits_gkf': splits_gkf,
        'splits_10f': splits_10f,
        'splits_seq': splits_seq,
        'X_esm': X_esm,
        'X_unrel_graph': X_unrel_graph,
        'X_rel_graph': X_rel_graph,
        'z_rel_5': z_rel_5,
        'z_rel_10': z_rel_10,
        'z_rel_15': z_rel_15,
        'z_rel_20': z_rel_20,
        'X_tab29': X_tab29,
        'X_physics': X_physics,
        'X_evo': X_evo,
        'X_iface': X_iface,
        'X_iface_only': X_iface_only,
        'X_whole_box': X_whole_box,
        'X_rna': X_rna
    }
    return feature_pack

def run_benchmark():
    print("================================================================================")
    print("RUNNING REFINED MUTANT BENCHMARK & MULTI-MODAL ABLATIONS")
    print("================================================================================")

    data = load_all_features()
    y = data['y']
    splits_gkf = data['splits_gkf']
    splits_10f = data['splits_10f']
    splits_seq = data['splits_seq']

    # --------------------------------------------------------------------------
    # 1. Modality Hierarchy Definitions
    # --------------------------------------------------------------------------
    X_esm = data['X_esm']
    X_rel = data['X_rel_graph']
    X_unrel = data['X_unrel_graph']
    X_tab = data['X_tab29']
    X_phys = data['X_physics']
    X_evo = data['X_evo']
    X_iface = data['X_iface']
    X_rna = data['X_rna']

    models_config = {
        '1. ESM-2 Only': X_esm,
        '2. Relaxed 3D Graph Only': X_rel,
        '3. ESM + Unrelaxed Graph (Baseline D)': np.hstack([X_esm, X_unrel]),
        '4. ESM + Relaxed Graph (Ablation 1)': np.hstack([X_esm, X_rel]),
        '5. ESM + Relaxed Graph + 29 Feats': np.hstack([X_esm, X_rel, X_tab]),
        '6. ESM + Relaxed Graph + Physics': np.hstack([X_esm, X_rel, X_phys]),
        '7. ESM + Relaxed Graph + Evolutionary': np.hstack([X_esm, X_rel, X_evo]),
        '8. Full Multimodal (All Local & Interface)': np.hstack([X_esm, X_rel, X_tab, X_phys, X_evo, X_iface]),
        '9. Full Multimodal + External Pretraining': np.hstack([X_esm, X_rel, X_tab, X_phys, X_evo, X_iface, X_rna])
    }

    scorecard_rows = []
    oof_gkf_dict = {}
    oof_10f_dict = {}

    print("\n--- Protocol 1: Strict 5-Fold GroupKFold by PDB Complex ---")
    for m_name, X_mat in models_config.items():
        oof, metrics = train_eval_xgboost_cv(X_mat, y, splits_gkf)
        oof_gkf_dict[m_name] = oof
        row = {'Protocol': 'GroupKFold_PDB', 'Model': m_name}
        row.update(metrics)
        scorecard_rows.append(row)
        print(f"  {m_name:<42s} | r={metrics['Pearson_r']:.4f} | R2={metrics['R2']:.4f} | MAE={metrics['MAE']:.4f} kcal/mol | RMSE={metrics['RMSE']:.4f}")

    # Stacking Ensemble for GroupKFold
    ens_oof_gkf, ens_metrics_gkf = train_stacking_ensemble(
        {k: oof_gkf_dict[k] for k in ['1. ESM-2 Only', '2. Relaxed 3D Graph Only', '4. ESM + Relaxed Graph (Ablation 1)', '8. Full Multimodal (All Local & Interface)', '9. Full Multimodal + External Pretraining']},
        y, splits_gkf
    )
    oof_gkf_dict['10. Stacking Ensemble'] = ens_oof_gkf
    row_ens = {'Protocol': 'GroupKFold_PDB', 'Model': '10. Stacking Ensemble'}
    row_ens.update(ens_metrics_gkf)
    scorecard_rows.append(row_ens)
    print(f"  {'10. Stacking Ensemble':<42s} | r={ens_metrics_gkf['Pearson_r']:.4f} | R2={ens_metrics_gkf['R2']:.4f} | MAE={ens_metrics_gkf['MAE']:.4f} kcal/mol | RMSE={ens_metrics_gkf['RMSE']:.4f}")

    print("\n--- Protocol 2: 10-Fold Cross-Validation (Historical Comparability) ---")
    for m_name, X_mat in models_config.items():
        oof, metrics = train_eval_xgboost_cv(X_mat, y, splits_10f)
        oof_10f_dict[m_name] = oof
        row = {'Protocol': '10Fold_CV', 'Model': m_name}
        row.update(metrics)
        scorecard_rows.append(row)
        print(f"  {m_name:<42s} | r={metrics['Pearson_r']:.4f} | R2={metrics['R2']:.4f} | MAE={metrics['MAE']:.4f} kcal/mol | RMSE={metrics['RMSE']:.4f}")

    # Stacking Ensemble for 10-Fold
    ens_oof_10f, ens_metrics_10f = train_stacking_ensemble(
        {k: oof_10f_dict[k] for k in ['1. ESM-2 Only', '2. Relaxed 3D Graph Only', '4. ESM + Relaxed Graph (Ablation 1)', '8. Full Multimodal (All Local & Interface)', '9. Full Multimodal + External Pretraining']},
        y, splits_10f
    )
    oof_10f_dict['10. Stacking Ensemble'] = ens_oof_10f
    row_ens_10f = {'Protocol': '10Fold_CV', 'Model': '10. Stacking Ensemble'}
    row_ens_10f.update(ens_metrics_10f)
    scorecard_rows.append(row_ens_10f)
    print(f"  {'10. Stacking Ensemble':<42s} | r={ens_metrics_10f['Pearson_r']:.4f} | R2={ens_metrics_10f['R2']:.4f} | MAE={ens_metrics_10f['MAE']:.4f} kcal/mol | RMSE={ens_metrics_10f['RMSE']:.4f}")

    print("\n--- Protocol 3: 5-Fold Sequence Cluster GroupKFold ---")
    for m_name in ['3. ESM + Unrelaxed Graph (Baseline D)', '4. ESM + Relaxed Graph (Ablation 1)', '8. Full Multimodal (All Local & Interface)', '9. Full Multimodal + External Pretraining']:
        X_mat = models_config[m_name]
        _, metrics = train_eval_xgboost_cv(X_mat, y, splits_seq)
        row = {'Protocol': 'SeqCluster_GroupKFold', 'Model': m_name}
        row.update(metrics)
        scorecard_rows.append(row)
        print(f"  {m_name:<42s} | r={metrics['Pearson_r']:.4f} | R2={metrics['R2']:.4f} | MAE={metrics['MAE']:.4f} kcal/mol | RMSE={metrics['RMSE']:.4f}")

    df_scorecard = pd.DataFrame(scorecard_rows)
    out_scorecard = "results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv"
    df_scorecard.to_csv(out_scorecard, index=False)
    print(f"\n[SAVED] {out_scorecard}")

    # --------------------------------------------------------------------------
    # 2. Phase 3 & 13: Unrelaxed vs. Relaxed Statistical Significance Analysis
    # --------------------------------------------------------------------------
    print("\n--- PHASE 3 & 13: UNRELAXED VS RELAXED HYPOTHESIS TESTING ---")
    oof_unrel = oof_gkf_dict['3. ESM + Unrelaxed Graph (Baseline D)']
    oof_rel = oof_gkf_dict['4. ESM + Relaxed Graph (Ablation 1)']

    err_unrel = np.abs(y - oof_unrel)
    err_rel = np.abs(y - oof_rel)

    t_stat, p_ttest = stats.ttest_rel(err_unrel, err_rel)
    w_stat, p_wilcox = stats.wilcoxon(err_unrel, err_rel)

    m_unrel = compute_metrics(y, oof_unrel)
    m_rel = compute_metrics(y, oof_rel)

    delta_r = m_rel['Pearson_r'] - m_unrel['Pearson_r']
    delta_r2 = m_rel['R2'] - m_unrel['R2']
    delta_mae = m_rel['MAE'] - m_unrel['MAE']
    delta_rmse = m_rel['RMSE'] - m_unrel['RMSE']

    stat_records = [{
        'Comparison': 'Unrelaxed vs Relaxed Graph (GroupKFold)',
        'Unrelaxed_Pearson_r': m_unrel['Pearson_r'],
        'Relaxed_Pearson_r': m_rel['Pearson_r'],
        'Delta_Pearson_r': round(delta_r, 4),
        'Unrelaxed_R2': m_unrel['R2'],
        'Relaxed_R2': m_rel['R2'],
        'Delta_R2': round(delta_r2, 4),
        'Unrelaxed_MAE': m_unrel['MAE'],
        'Relaxed_MAE': m_rel['MAE'],
        'Delta_MAE': round(delta_mae, 4),
        'Paired_t_pvalue': float(p_ttest),
        'Wilcoxon_pvalue': float(p_wilcox),
        'Statistically_Significant': bool(p_wilcox < 0.05)
    }]
    df_stat = pd.DataFrame(stat_records)
    out_stat = "results/final_benchmark/statistical_significance_tests.csv"
    df_stat.to_csv(out_stat, index=False)
    print(f"  Delta r:  {delta_r:+.4f} (Unrel: {m_unrel['Pearson_r']:.4f} -> Rel: {m_rel['Pearson_r']:.4f})")
    print(f"  Delta R2: {delta_r2:+.4f} (Unrel: {m_unrel['R2']:.4f} -> Rel: {m_rel['R2']:.4f})")
    print(f"  Delta MAE: {delta_mae:+.4f} kcal/mol (Unrel: {m_unrel['MAE']:.4f} -> Rel: {m_rel['MAE']:.4f})")
    print(f"  Paired t-test p-value: {p_ttest:.5e}")
    print(f"  Wilcoxon signed-rank p-value: {p_wilcox:.5e}")
    print(f"[SAVED] {out_stat}")

    # Also save detailed relaxation ablation table
    rel_ablation_df = pd.DataFrame([
        {'Configuration': 'WT + Unrelaxed Mutant', 'Pearson_r': m_unrel['Pearson_r'], 'Spearman_rho': m_unrel['Spearman_rho'], 'MAE': m_unrel['MAE'], 'RMSE': m_unrel['RMSE'], 'R2': m_unrel['R2']},
        {'Configuration': 'WT + Relaxed Mutant', 'Pearson_r': m_rel['Pearson_r'], 'Spearman_rho': m_rel['Spearman_rho'], 'MAE': m_rel['MAE'], 'RMSE': m_rel['RMSE'], 'R2': m_rel['R2']}
    ])
    out_rel_abl = "results/final_benchmark/relaxation_ablation_comparison.csv"
    rel_ablation_df.to_csv(out_rel_abl, index=False)

    # --------------------------------------------------------------------------
    # 3. Phase 4: Spatial Radius Ablation (5A vs 10A vs 15A vs 20A vs Multi-Scale)
    # --------------------------------------------------------------------------
    print("\n--- PHASE 4: SPATIAL RADIUS ABLATION ---")
    radii_configs = {
        '5A Only': np.hstack([X_esm, data['z_rel_5']]),
        '10A Only': np.hstack([X_esm, data['z_rel_10']]),
        '15A Only': np.hstack([X_esm, data['z_rel_15']]),
        '20A Only': np.hstack([X_esm, data['z_rel_20']]),
        'Multi-Scale Concat (5+10+15+20A)': np.hstack([X_esm, X_rel])
    }
    radius_rows = []
    for r_name, X_rad in radii_configs.items():
        _, m_rad = train_eval_xgboost_cv(X_rad, y, splits_gkf)
        row_r = {'Radius_Cutoff': r_name}
        row_r.update(m_rad)
        radius_rows.append(row_r)
        print(f"  {r_name:<30s} | r={m_rad['Pearson_r']:.4f} | R2={m_rad['R2']:.4f} | MAE={m_rad['MAE']:.4f} kcal/mol")

    df_radius = pd.DataFrame(radius_rows)
    out_radius = "results/final_benchmark/radius_ablation_comparison.csv"
    df_radius.to_csv(out_radius, index=False)
    print(f"[SAVED] {out_radius}")

    # --------------------------------------------------------------------------
    # 4. Phase 5: Interface-Only vs Whole-Box Ablation
    # --------------------------------------------------------------------------
    print("\n--- PHASE 5: INTERFACE-ONLY VS WHOLE-BOX ABLATION ---")
    iface_configs = {
        'Whole Local Box Features (Deltas)': np.hstack([X_esm, X_rel, data['X_whole_box']]),
        'Interface-Only Isolated Features': np.hstack([X_esm, X_rel, data['X_iface_only']]),
        'Combined Decoupled (Interface + Whole-Box)': np.hstack([X_esm, X_rel, data['X_iface']])
    }
    iface_rows = []
    for if_name, X_if in iface_configs.items():
        _, m_if = train_eval_xgboost_cv(X_if, y, splits_gkf)
        row_if = {'Feature_Decomposition': if_name}
        row_if.update(m_if)
        iface_rows.append(row_if)
        print(f"  {if_name:<40s} | r={m_if['Pearson_r']:.4f} | R2={m_if['R2']:.4f} | MAE={m_if['MAE']:.4f} kcal/mol")

    df_iface = pd.DataFrame(iface_rows)
    out_iface = "results/final_benchmark/interface_ablation_comparison.csv"
    df_iface.to_csv(out_iface, index=False)
    print(f"[SAVED] {out_iface}")

    # --------------------------------------------------------------------------
    # 5. Export Master Out-of-Fold Prediction Tables
    # --------------------------------------------------------------------------
    df_oof_gkf = pd.DataFrame({
        'Entry_ID': data['entry_ids'],
        'PDB': data['pdbs'],
        'Experimental_DeltaDeltaG': y,
        'Pred_ESM_Only': oof_gkf_dict['1. ESM-2 Only'],
        'Pred_Relaxed_Graph_Only': oof_gkf_dict['2. Relaxed 3D Graph Only'],
        'Pred_ESM_Unrelaxed_Baseline_D': oof_gkf_dict['3. ESM + Unrelaxed Graph (Baseline D)'],
        'Pred_ESM_Relaxed_Model_4': oof_gkf_dict['4. ESM + Relaxed Graph (Ablation 1)'],
        'Pred_Full_Multimodal': oof_gkf_dict['8. Full Multimodal (All Local & Interface)'],
        'Pred_Full_Pretrained': oof_gkf_dict['9. Full Multimodal + External Pretraining'],
        'Pred_Stacking_Ensemble': oof_gkf_dict['10. Stacking Ensemble']
    })
    out_oof_gkf = "results/final_benchmark/master_oof_predictions_groupkfold.csv"
    df_oof_gkf.to_csv(out_oof_gkf, index=False)
    print(f"\n[SAVED] Master OOF GroupKFold predictions: {out_oof_gkf}")

    df_oof_10f = pd.DataFrame({
        'Entry_ID': data['entry_ids'],
        'PDB': data['pdbs'],
        'Experimental_DeltaDeltaG': y,
        'Pred_ESM_Only': oof_10f_dict['1. ESM-2 Only'],
        'Pred_Relaxed_Graph_Only': oof_10f_dict['2. Relaxed 3D Graph Only'],
        'Pred_ESM_Unrelaxed_Baseline_D': oof_10f_dict['3. ESM + Unrelaxed Graph (Baseline D)'],
        'Pred_ESM_Relaxed_Model_4': oof_10f_dict['4. ESM + Relaxed Graph (Ablation 1)'],
        'Pred_Full_Multimodal': oof_10f_dict['8. Full Multimodal (All Local & Interface)'],
        'Pred_Full_Pretrained': oof_10f_dict['9. Full Multimodal + External Pretraining'],
        'Pred_Stacking_Ensemble': oof_10f_dict['10. Stacking Ensemble']
    })
    out_oof_10f = "results/final_benchmark/master_oof_predictions_10fold.csv"
    df_oof_10f.to_csv(out_oof_10f, index=False)
    print(f"[SAVED] Master OOF 10-Fold predictions: {out_oof_10f}")

    print("\nBenchmark execution and multi-modal ablation suite completed successfully!\n")

if __name__ == '__main__':
    run_benchmark()
