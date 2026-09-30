"""
23_feature_ablation.py
Trains diagnostic baseline models (Ridge, ElasticNet, RandomForest, XGBoost)
across modalities and feature sets to evaluate representation quality:
  - Sequence-only, Physics-only, Graph-only, Biophysical-only, and Multimodal
  - Evaluates on 5-Fold GroupKFold (train pool) and Zero-Shot Benchmark (976 mutations)
  - Ensures ZERO benchmark leakage (fit strictly on training mutations)
  - Saves scorecards:
    * results/stage2_multimodal/protein_mutation_scorecard.csv
    * results/stage2_multimodal/dna_mutation_scorecard.csv
    * results/stage2_multimodal/interaction_scorecard.csv
    * results/stage2_multimodal/feature_ablation_summary.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
import xgboost as xgb

def calc_metrics(y_true, y_pred):
    valid = ~(np.isnan(y_true) | np.isnan(y_pred))
    yt, yp = y_true[valid], y_pred[valid]
    if len(yt) < 5 or np.std(yp) < 1e-6:
        return {"pearson_r": 0.0, "spearman_rho": 0.0, "r2": -1.0, "mae": 99.0, "rmse": 99.0}
    r, _ = pearsonr(yt, yp)
    rho, _ = spearmanr(yt, yp)
    r2 = r2_score(yt, yp)
    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))
    return {
        "pearson_r": round(float(r), 4),
        "spearman_rho": round(float(rho), 4),
        "r2": round(float(r2), 4),
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4)
    }

def run_feature_ablations():
    print("=== [STAGE 2 - STEP 23] Running Diagnostic Baseline Models & Modality Ablations ===")
    res_dir = "results/stage2_multimodal"
    os.makedirs(res_dir, exist_ok=True)
    
    # 1. Protein Mutation Matrix
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    bench_prot = prot_mat[prot_mat["is_benchmark"]].copy()
    
    y_train_prot = train_prot["normalized_ddg_median"].values
    y_bench_prot = bench_prot["normalized_ddg_median"].values
    groups_train_prot = train_prot["pdb_id"].values
    
    esm_cols = [c for c in prot_mat.columns if c.startswith("esm_")]
    graph_cols = [c for c in prot_mat.columns if any(k in c for k in ["node_count", "edge_count", "avg_degree", "clustering_coefficient", "delta_volume", "delta_graph_degree", "contacts_"])]
    energy_cols = [c for c in prot_mat.columns if any(k in c for k in ["Delta_E", "E_elec", "E_vdw", "E_solv", "E_hbond", "Total_MM"])]
    bio_cols = [c for c in prot_mat.columns if c.startswith("bio_")]
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    topo_cols = [c for c in prot_mat.columns if c.startswith("topo_") and c in num_cols_set]
    
    feature_sets = [
        ("ESM2_Sequence_Only", esm_cols),
        ("Physics_Energy_Only", energy_cols),
        ("Graph_Topology_Only", graph_cols + topo_cols),
        ("Biophysical_Deltas_Only", bio_cols),
        ("Sequence_Plus_Physics", esm_cols + energy_cols),
        ("All_Multimodal_Features", esm_cols + graph_cols + energy_cols + bio_cols + topo_cols)
    ]
    
    models = [
        ("Ridge", lambda: Ridge(alpha=10.0)),
        ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)),
        ("XGBoost", lambda: xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=2026, n_jobs=-1))
    ]
    
    scorecard_rows = []
    
    print(f"Running ablations on Protein Mutations (Train: {len(train_prot)}, Benchmark: {len(bench_prot)})...")
    
    for fset_name, cols in feature_sets:
        if not cols:
            continue
        X_tr_raw = train_prot[cols].fillna(0.0).values
        X_bm_raw = bench_prot[cols].fillna(0.0).values
        
        for model_name, model_fn in models:
            # 5-Fold GroupKFold CV on train pool
            gkf = GroupKFold(n_splits=5)
            cv_oof = np.zeros(len(y_train_prot))
            
            for trn_idx, val_idx in gkf.split(X_tr_raw, y_train_prot, groups=groups_train_prot):
                scaler = StandardScaler()
                X_tr_scaled = scaler.fit_transform(X_tr_raw[trn_idx])
                X_va_scaled = scaler.transform(X_tr_raw[val_idx])
                
                m = model_fn()
                m.fit(X_tr_scaled, y_train_prot[trn_idx])
                cv_oof[val_idx] = m.predict(X_va_scaled)
                
            cv_metrics = calc_metrics(y_train_prot, cv_oof)
            
            # Zero-shot evaluation on Benchmark
            full_scaler = StandardScaler()
            X_tr_full_scaled = full_scaler.fit_transform(X_tr_raw)
            X_bm_scaled = full_scaler.transform(X_bm_raw)
            
            m_full = model_fn()
            m_full.fit(X_tr_full_scaled, y_train_prot)
            bm_preds = m_full.predict(X_bm_scaled)
            bm_metrics = calc_metrics(y_bench_prot, bm_preds)
            
            scorecard_rows.append({
                "modality_set": fset_name,
                "model": model_name,
                "feature_count": len(cols),
                "cv_group_pearson_r": cv_metrics["pearson_r"],
                "cv_group_spearman_rho": cv_metrics["spearman_rho"],
                "cv_group_r2": cv_metrics["r2"],
                "cv_group_mae": cv_metrics["mae"],
                "benchmark_pearson_r": bm_metrics["pearson_r"],
                "benchmark_spearman_rho": bm_metrics["spearman_rho"],
                "benchmark_r2": bm_metrics["r2"],
                "benchmark_mae": bm_metrics["mae"]
            })
            
    df_prot_score = pd.DataFrame(scorecard_rows)
    out_prot_score = f"{res_dir}/protein_mutation_scorecard.csv"
    df_prot_score.to_csv(out_prot_score, index=False)
    print(f"Saved protein mutation scorecard to {out_prot_score}")
    
    # 2. DNA Mutation Matrix Diagnostic (CV on 502 DNA mutations)
    dna_mat = pd.read_parquet("data/unified_2026/stage2/dna/dna_mutation_features.parquet")
    dna_train = dna_mat[dna_mat.get("in_clean_train_pool", pd.Series([True]*len(dna_mat)))].copy()
    y_dna = dna_train["normalized_ddg_median"].values
    
    dna_feat_cols = [c for c in dna_train.select_dtypes(include=[np.number]).columns if not c.startswith("normalized_ddg") and c not in ["pos", "in_clean_train_pool"]]
    X_dna = dna_train[dna_feat_cols].fillna(0.0).values
    
    dna_score_rows = []
    gkf_dna = GroupKFold(n_splits=5)
    groups_dna = dna_train["pdb_id"].values
    
    for mname, mfn in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026))]:
        oof = np.zeros(len(y_dna))
        for trn_idx, val_idx in gkf_dna.split(X_dna, y_dna, groups=groups_dna):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dna[trn_idx])
            X_va = sc.transform(X_dna[val_idx])
            m = mfn()
            m.fit(X_tr, y_dna[trn_idx])
            oof[val_idx] = m.predict(X_va)
        d_met = calc_metrics(y_dna, oof)
        dna_score_rows.append({
            "model": mname,
            "feature_count": len(dna_feat_cols),
            "cv_group_pearson_r": d_met["pearson_r"],
            "cv_group_spearman_rho": d_met["spearman_rho"],
            "cv_group_r2": d_met["r2"],
            "cv_group_mae": d_met["mae"]
        })
    df_dna_score = pd.DataFrame(dna_score_rows)
    out_dna_score = f"{res_dir}/dna_mutation_scorecard.csv"
    df_dna_score.to_csv(out_dna_score, index=False)
    print(f"Saved DNA mutation scorecard to {out_dna_score}")
    
    # 3. Interaction Matrix Diagnostic (Affinity-measured complexes)
    inter_mat = pd.read_parquet("data/unified_2026/stage2/interaction/interaction_features.parquet")
    inter_aff = inter_mat[inter_mat["has_affinity_label"]].copy()
    y_inter = inter_aff["experimental_dg_kcal_mol"].values
    inter_feat_cols = [c for c in inter_aff.select_dtypes(include=[np.number]).columns if not c.startswith("experimental_dg") and c not in ["has_affinity_label"]]
    X_inter = inter_aff[inter_feat_cols].fillna(0.0).values
    
    inter_score_rows = []
    gkf_inter = GroupKFold(n_splits=5)
    groups_inter = inter_aff["pdb_id"].values
    
    for mname, mfn in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=6, random_state=2026))]:
        oof = np.zeros(len(y_inter))
        for trn_idx, val_idx in gkf_inter.split(X_inter, y_inter, groups=groups_inter):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_inter[trn_idx])
            X_va = sc.transform(X_inter[val_idx])
            m = mfn()
            m.fit(X_tr, y_inter[trn_idx])
            oof[val_idx] = m.predict(X_va)
        i_met = calc_metrics(y_inter, oof)
        inter_score_rows.append({
            "model": mname,
            "feature_count": len(inter_feat_cols),
            "cv_group_pearson_r": i_met["pearson_r"],
            "cv_group_spearman_rho": i_met["spearman_rho"],
            "cv_group_r2": i_met["r2"],
            "cv_group_mae": i_met["mae"]
        })
    df_inter_score = pd.DataFrame(inter_score_rows)
    out_inter_score = f"{res_dir}/interaction_scorecard.csv"
    df_inter_score.to_csv(out_inter_score, index=False)
    print(f"Saved interaction scorecard to {out_inter_score}")
    
    # Save combined ablation summary
    df_prot_score.to_csv(f"{res_dir}/feature_ablation_summary.csv", index=False)
    print("Ablation Top Results:")
    print(df_prot_score.sort_values(by="benchmark_pearson_r", ascending=False).head(5)[["modality_set", "model", "cv_group_pearson_r", "benchmark_pearson_r", "benchmark_mae"]].to_string(index=False))
    print()
    return df_prot_score

if __name__ == "__main__":
    run_feature_ablations()
