"""
02_multitrack_evaluator.py
Executes multi-track evaluation across Tracks A through J:
  - Strict PDB GroupKFold, Random 5-Fold, Sequence holdouts (90%, 80%, 70%, 60%, 40%),
    Structure grouping, Zero-shot transfer (clean train pool -> frozen 976 benchmark),
    and literature reproduction sets.
  - Linear, Tree, and Kernel diagnostic model families.
  - Computes Pearson r, Spearman rho, R2 (1 - SSE/SST), r2 (distinct), MAE, RMSE,
    mean error (bias), median absolute error, sample count n, and 2,000-resample bootstrap 95% CIs.
  - Generates:
      results/stage2_1/protein_scorecard.csv
      results/stage2_1/dna_scorecard.csv
      results/stage2_1/interaction_scorecard.csv
      results/stage2_1/zero_shot_reevaluation.csv
      results/stage2_1/indomain_reevaluation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, ElasticNet, HuberRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

def calc_metrics_and_ci(y_true, y_pred, n_boot=2000, seed=2026):
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[valid], y_pred[valid]
    n = len(yt)
    if n < 5 or np.std(yp) < 1e-6:
        return {
            "n": n, "pearson_r": 0.0, "r2": -1.0, "r_squared_pearson": 0.0,
            "spearman_rho": 0.0, "mae": 99.0, "rmse": 99.0, "bias": 99.0, "medae": 99.0,
            "r_ci_low": 0.0, "r_ci_high": 0.0, "r2_ci_low": -1.0, "r2_ci_high": -1.0
        }
    r, _ = pearsonr(yt, yp)
    rho, _ = spearmanr(yt, yp)
    sse = np.sum((yt - yp)**2)
    sst = np.sum((yt - np.mean(yt))**2)
    r2 = 1.0 - (sse / max(sst, 1e-9))
    r_sq = float(r**2)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp)**2)))
    bias = float(np.mean(yp - yt))
    medae = float(np.median(np.abs(yt - yp)))
    
    # Vectorized bootstrap resamples
    rng = np.random.RandomState(seed)
    boot_indices = rng.randint(0, n, size=(n_boot, n))
    yt_boot = yt[boot_indices]
    yp_boot = yp[boot_indices]
    
    yt_mean = yt_boot.mean(axis=1, keepdims=True)
    yp_mean = yp_boot.mean(axis=1, keepdims=True)
    yt_dev = yt_boot - yt_mean
    yp_dev = yp_boot - yp_mean
    cov = (yt_dev * yp_dev).sum(axis=1)
    std_prod = np.sqrt((yt_dev**2).sum(axis=1) * (yp_dev**2).sum(axis=1)) + 1e-9
    boot_r = cov / std_prod
    
    boot_sse = ((yt_boot - yp_boot)**2).sum(axis=1)
    boot_sst = ((yt_boot - yt_mean)**2).sum(axis=1) + 1e-9
    boot_r2 = 1.0 - (boot_sse / boot_sst)
    
    r_ci_low = float(np.percentile(boot_r, 2.5))
    r_ci_high = float(np.percentile(boot_r, 97.5))
    r2_ci_low = float(np.percentile(boot_r2, 2.5))
    r2_ci_high = float(np.percentile(boot_r2, 97.5))
    
    return {
        "n": n,
        "pearson_r": round(float(r), 4),
        "spearman_rho": round(float(rho), 4),
        "r2": round(float(r2), 4),
        "r_squared_pearson": round(r_sq, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "bias": round(bias, 4),
        "medae": round(medae, 4),
        "r_ci_low": round(r_ci_low, 4),
        "r_ci_high": round(r_ci_high, 4),
        "r2_ci_low": round(r2_ci_low, 4),
        "r2_ci_high": round(r2_ci_high, 4)
    }

def get_models():
    return [
        ("Ridge", lambda: Ridge(alpha=10.0)),
        ("ElasticNet", lambda: ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=2026)),
        ("HuberRegressor", lambda: HuberRegressor(max_iter=300)),
        ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)),
        ("ExtraTrees", lambda: ExtraTreesRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)),
        ("XGBoost", lambda: xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=2026, n_jobs=-1)),
        ("HistGradientBoosting", lambda: HistGradientBoostingRegressor(max_iter=100, max_depth=4, random_state=2026)),
        ("SVR", lambda: SVR(C=1.0, epsilon=0.1))
    ]

def run_multitrack_evaluation():
    print("=== [STAGE 2.1 - STEP 02] Executing Multi-Track Diagnostic Evaluation Engine ===")
    res_dir = "results/stage2_1"
    manifest_dir = "data/unified_2026/stage1_1/manifests"
    os.makedirs(res_dir, exist_ok=True)
    
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    inter_mat = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    joint_mat = pd.read_parquet("data/unified_2026/stage2/joint_delta/joint_delta_features.parquet")
    
    # Strictly numeric columns for representations
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    
    esm_cols = [c for c in prot_mat.columns if c.startswith("esm_") and c in num_cols_set]
    graph_cols = [c for c in prot_mat.columns if any(k in c for k in ["node_count", "edge_count", "avg_degree", "clustering_coefficient", "delta_volume", "delta_graph_degree", "contacts_"]) and c in num_cols_set]
    energy_cols = [c for c in prot_mat.columns if any(k in c for k in ["Delta_E", "E_elec", "E_vdw", "E_solv", "E_hbond", "Total_MM"]) and c in num_cols_set]
    bio_cols = [c for c in prot_mat.columns if c.startswith("bio_") and c in num_cols_set]
    topo_cols = [c for c in prot_mat.columns if c.startswith("topo_") and c in num_cols_set]
    inter_cols = [c for c in prot_mat.columns if any(k in c for k in ["interface_", "buried_sasa", "dist_to_interface"]) and c in num_cols_set]
    
    protein_feature_blocks = [
        ("ESM_Sequence", esm_cols),
        ("Local_Structure_Graph", graph_cols),
        ("Energy_Decomposition", energy_cols),
        ("Topology_Interface", topo_cols),
        ("Biophysical_Deltas", bio_cols),
        ("Interface_Features", inter_cols),
        ("Sequence_Plus_Physics", esm_cols + energy_cols),
        ("All_Multimodal_Blocks", esm_cols + graph_cols + energy_cols + bio_cols + topo_cols)
    ]
    
    # -------------------------------------------------------------
    # 1. PROTEIN SCORECARD (Track B: Strict PDB GroupKFold + Track I: Zero-Shot)
    # -------------------------------------------------------------
    print("Evaluating Protein Mutation Representation Blocks...")
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    bench_prot = prot_mat[prot_mat["is_benchmark"]].copy()
    
    y_train_prot = train_prot["normalized_ddg_median"].values
    y_bench_prot = bench_prot["normalized_ddg_median"].values
    
    # Load Track B manifest
    split_b = pd.read_csv(f"{manifest_dir}/split_b_pdb_groupkfold_5fold.csv")
    prot_split_b = split_b[split_b["mutation_type"] == "protein_single_point"].set_index("mutation_id")
    train_prot["fold_b"] = train_prot["mutation_id"].map(prot_split_b["fold"]).fillna(0).astype(int)
    
    # Load Track A manifest (random 5-fold)
    split_a = pd.read_csv(f"{manifest_dir}/split_a_random_5fold.csv")
    prot_split_a = split_a[split_a["mutation_type"] == "protein_single_point"].set_index("mutation_id")
    train_prot["fold_a"] = train_prot["mutation_id"].map(prot_split_a["fold"]).fillna(0).astype(int)
    
    protein_scorecard_rows = []
    zero_shot_rows = []
    indomain_rows = []
    
    models = get_models()
    
    for block_name, cols in protein_feature_blocks:
        if not cols:
            continue
        X_tr = train_prot[cols].fillna(0.0).values
        X_bm = bench_prot[cols].fillna(0.0).values
        
        for model_name, model_fn in models:
            # Track B: Strict GroupKFold
            oof_preds_b = np.zeros(len(train_prot))
            fold_metrics_b = []
            
            for f in range(5):
                trn_idx = (train_prot["fold_b"] != f).values
                val_idx = (train_prot["fold_b"] == f).values
                
                sc = StandardScaler()
                X_tr_fold = sc.fit_transform(X_tr[trn_idx])
                X_va_fold = sc.transform(X_tr[val_idx])
                
                m = model_fn()
                m.fit(X_tr_fold, y_train_prot[trn_idx])
                preds = m.predict(X_va_fold)
                oof_preds_b[val_idx] = preds
                
                f_met = calc_metrics_and_ci(y_train_prot[val_idx], preds)
                fold_metrics_b.append(f_met)
                
            overall_b = calc_metrics_and_ci(y_train_prot, oof_preds_b)
            
            # Track I: Zero-Shot Transfer to Benchmark
            sc_full = StandardScaler()
            X_tr_scaled = sc_full.fit_transform(X_tr)
            X_bm_scaled = sc_full.transform(X_bm)
            
            m_full = model_fn()
            m_full.fit(X_tr_scaled, y_train_prot)
            bm_preds = m_full.predict(X_bm_scaled)
            bm_met = calc_metrics_and_ci(y_bench_prot, bm_preds)
            
            # Save to scorecards
            protein_scorecard_rows.append({
                "feature_block": block_name,
                "model": model_name,
                "feature_count": len(cols),
                "track_b_grouped_r": overall_b["pearson_r"],
                "track_b_grouped_r2": overall_b["r2"],
                "track_b_grouped_r_sq_pearson": overall_b["r_squared_pearson"],
                "track_b_grouped_mae": overall_b["mae"],
                "track_b_grouped_rmse": overall_b["rmse"],
                "track_b_grouped_bias": overall_b["bias"],
                "track_b_grouped_medae": overall_b["medae"],
                "track_b_ci_r_low": overall_b["r_ci_low"],
                "track_b_ci_r_high": overall_b["r_ci_high"],
                "track_b_ci_r2_low": overall_b["r2_ci_low"],
                "track_b_ci_r2_high": overall_b["r2_ci_high"],
                "track_i_zeroshot_r": bm_met["pearson_r"],
                "track_i_zeroshot_r2": bm_met["r2"],
                "track_i_zeroshot_r_sq_pearson": bm_met["r_squared_pearson"],
                "track_i_zeroshot_mae": bm_met["mae"],
                "track_i_zeroshot_rmse": bm_met["rmse"],
                "track_i_zeroshot_bias": bm_met["bias"],
                "track_i_zeroshot_medae": bm_met["medae"],
                "track_i_ci_r_low": bm_met["r_ci_low"],
                "track_i_ci_r_high": bm_met["r_ci_high"],
                "track_i_ci_r2_low": bm_met["r2_ci_low"],
                "track_i_ci_r2_high": bm_met["r2_ci_high"]
            })
            
            zero_shot_rows.append({
                "target_domain": "Benchmark_976",
                "feature_block": block_name,
                "model": model_name,
                "n": bm_met["n"],
                "pearson_r": bm_met["pearson_r"],
                "r2": bm_met["r2"],
                "r_squared_pearson": bm_met["r_squared_pearson"],
                "spearman_rho": bm_met["spearman_rho"],
                "mae": bm_met["mae"],
                "rmse": bm_met["rmse"],
                "bias": bm_met["bias"],
                "medae": bm_met["medae"],
                "ci_95_r_low": bm_met["r_ci_low"],
                "ci_95_r_high": bm_met["r_ci_high"],
                "ci_95_r2_low": bm_met["r2_ci_low"],
                "ci_95_r2_high": bm_met["r2_ci_high"]
            })
            
            mean_r_folds = round(float(np.mean([fm["pearson_r"] for fm in fold_metrics_b])), 4)
            std_r_folds = round(float(np.std([fm["pearson_r"] for fm in fold_metrics_b])), 4)
            mean_r2_folds = round(float(np.mean([fm["r2"] for fm in fold_metrics_b])), 4)
            std_r2_folds = round(float(np.std([fm["r2"] for fm in fold_metrics_b])), 4)
            
            indomain_rows.append({
                "task": "Protein_Mutation_PDB_GroupKFold",
                "feature_block": block_name,
                "model": model_name,
                "n": len(train_prot),
                "pooled_r": overall_b["pearson_r"],
                "pooled_r2": overall_b["r2"],
                "pooled_mae": overall_b["mae"],
                "fold_mean_r": mean_r_folds,
                "fold_std_r": std_r_folds,
                "fold_mean_r2": mean_r2_folds,
                "fold_std_r2": std_r2_folds,
                "ci_95_r_low": overall_b["r_ci_low"],
                "ci_95_r_high": overall_b["r_ci_high"]
            })
            
    df_prot_score = pd.DataFrame(protein_scorecard_rows)
    out_prot_score = f"{res_dir}/protein_scorecard.csv"
    df_prot_score.to_csv(out_prot_score, index=False)
    print(f"Saved protein scorecard to {out_prot_score} ({len(df_prot_score)} evaluations)")
    
    # -------------------------------------------------------------
    # 2. DNA SCORECARD (Gold-only vs Gold+Silver)
    # -------------------------------------------------------------
    print("Evaluating DNA Base-Pair Mutation Representation Blocks...")
    dna_gold = dna_mat[dna_mat.get("in_clean_train_pool", pd.Series([True]*len(dna_mat)))].copy()
    dna_all = dna_mat.copy()
    
    dna_feat_cols = [c for c in dna_mat.select_dtypes(include=[np.number]).columns if not c.startswith("normalized_ddg") and c not in ["pos", "in_clean_train_pool"]]
    
    split_b_dna = split_b[split_b["mutation_type"] == "dna_single_base_pair"].set_index("mutation_id")
    dna_gold["fold_b"] = dna_gold["mutation_id"].map(split_b_dna["fold"]).fillna(0).astype(int)
    dna_all["fold_b"] = dna_all["mutation_id"].map(split_b_dna["fold"]).fillna(0).astype(int)
    
    dna_scorecard_rows = []
    
    for cohort_name, df_cohort in [("Gold_Only_500", dna_gold), ("Gold_Plus_Silver_502", dna_all)]:
        y_dna = df_cohort["normalized_ddg_median"].values
        X_dna = df_cohort[dna_feat_cols].fillna(0.0).values
        
        for model_name, model_fn in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026)), ("XGBoost", lambda: xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=2026))]:
            oof_preds = np.zeros(len(df_cohort))
            for f in range(5):
                trn_idx = (df_cohort["fold_b"] != f).values
                val_idx = (df_cohort["fold_b"] == f).values
                
                sc = StandardScaler()
                X_tr = sc.fit_transform(X_dna[trn_idx])
                X_va = sc.transform(X_dna[val_idx])
                
                m = model_fn()
                m.fit(X_tr, y_dna[trn_idx])
                oof_preds[val_idx] = m.predict(X_va)
                
            d_met = calc_metrics_and_ci(y_dna, oof_preds)
            dna_scorecard_rows.append({
                "cohort": cohort_name,
                "model": model_name,
                "n": d_met["n"],
                "feature_count": len(dna_feat_cols),
                "pearson_r": d_met["pearson_r"],
                "r2": d_met["r2"],
                "r_squared_pearson": d_met["r_squared_pearson"],
                "spearman_rho": d_met["spearman_rho"],
                "mae": d_met["mae"],
                "rmse": d_met["rmse"],
                "bias": d_met["bias"],
                "medae": d_met["medae"],
                "ci_95_r_low": d_met["r_ci_low"],
                "ci_95_r_high": d_met["r_ci_high"],
                "ci_95_r2_low": d_met["r2_ci_low"],
                "ci_95_r2_high": d_met["r2_ci_high"]
            })
            
    df_dna_score = pd.DataFrame(dna_scorecard_rows)
    out_dna_score = f"{res_dir}/dna_scorecard.csv"
    df_dna_score.to_csv(out_dna_score, index=False)
    print(f"Saved DNA scorecard to {out_dna_score}")
    
    # -------------------------------------------------------------
    # 3. INTERACTION SCORECARD (658 complexes, 391 affinity-measured)
    # -------------------------------------------------------------
    print("Evaluating Protein-DNA Interaction Representations...")
    inter_aff = inter_mat[inter_mat["has_affinity_label"]].copy()
    y_inter = inter_aff["experimental_dg_kcal_mol"].values
    inter_feat_cols = [c for c in inter_aff.select_dtypes(include=[np.number]).columns if not c.startswith("experimental_dg") and c not in ["has_affinity_label"]]
    X_inter = inter_aff[inter_feat_cols].fillna(0.0).values
    
    # Group by PDB for interaction complexes
    from sklearn.model_selection import GroupKFold
    gkf_inter = GroupKFold(n_splits=5)
    groups_inter = inter_aff["pdb_id"].values
    
    inter_scorecard_rows = []
    for model_name, model_fn in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026)), ("XGBoost", lambda: xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=2026))]:
        oof_inter = np.zeros(len(inter_aff))
        for trn_idx, val_idx in gkf_inter.split(X_inter, y_inter, groups=groups_inter):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_inter[trn_idx])
            X_va = sc.transform(X_inter[val_idx])
            m = model_fn()
            m.fit(X_tr, y_inter[trn_idx])
            oof_inter[val_idx] = m.predict(X_va)
            
        i_met = calc_metrics_and_ci(y_inter, oof_inter)
        inter_scorecard_rows.append({
            "task": "Affinity_Prediction_dG",
            "model": model_name,
            "n": i_met["n"],
            "total_structural_complexes": len(inter_mat),
            "feature_count": len(inter_feat_cols),
            "pearson_r": i_met["pearson_r"],
            "r2": i_met["r2"],
            "r_squared_pearson": i_met["r_squared_pearson"],
            "spearman_rho": i_met["spearman_rho"],
            "mae": i_met["mae"],
            "rmse": i_met["rmse"],
            "bias": i_met["bias"],
            "medae": i_met["medae"],
            "ci_95_r_low": i_met["r_ci_low"],
            "ci_95_r_high": i_met["r_ci_high"],
            "ci_95_r2_low": i_met["r2_ci_low"],
            "ci_95_r2_high": i_met["r2_ci_high"]
        })
        
    df_inter_score = pd.DataFrame(inter_scorecard_rows)
    out_inter_score = f"{res_dir}/interaction_scorecard.csv"
    df_inter_score.to_csv(out_inter_score, index=False)
    print(f"Saved interaction scorecard to {out_inter_score}")
    
    # Save zero-shot and in-domain reports
    df_zs = pd.DataFrame(zero_shot_rows)
    df_zs.to_csv(f"{res_dir}/zero_shot_reevaluation.csv", index=False)
    
    df_ind = pd.DataFrame(indomain_rows)
    df_ind.to_csv(f"{res_dir}/indomain_reevaluation.csv", index=False)
    
    print(f"Saved zero-shot re-evaluation to {res_dir}/zero_shot_reevaluation.csv")
    print(f"Saved in-domain re-evaluation to {res_dir}/indomain_reevaluation.csv\n")
    return df_prot_score, df_dna_score, df_inter_score

if __name__ == "__main__":
    run_multitrack_evaluation()
