"""
03_wt_mut_delta_ablation.py
Executes the WT->MUT Delta representation track & modality ablation:
  - Compares:
      1. WT features only
      2. MUT features only
      3. WT + MUT features
      4. Directional Delta (MUT - WT)
      5. Full WT + MUT + Delta
  - Compares 16 modality combinations across Sequence, Graph, Energy, Topology, Biophysical, Interface
  - Evaluates on 5-Fold GroupKFold and Zero-shot Benchmark
  - Computes Pearson r, Spearman rho, R2 (1 - SSE/SST), r2, MAE, RMSE, 95% bootstrap CI
  - Generates:
      results/stage2_1/delta_ablation.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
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

def run_delta_ablation():
    print("=== [STAGE 2.1 - STEP 03] Executing WT->MUT Delta & Modality Ablation ===")
    res_dir = "results/stage2_1"
    manifest_dir = "data/unified_2026/stage1_1/manifests"
    os.makedirs(res_dir, exist_ok=True)
    
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    bench_prot = prot_mat[prot_mat["is_benchmark"]].copy()
    
    y_train = train_prot["normalized_ddg_median"].values
    y_bench = bench_prot["normalized_ddg_median"].values
    
    split_b = pd.read_csv(f"{manifest_dir}/split_b_pdb_groupkfold_5fold.csv")
    prot_split_b = split_b[split_b["mutation_type"] == "protein_single_point"].set_index("mutation_id")
    train_prot["fold_b"] = train_prot["mutation_id"].map(prot_split_b["fold"]).fillna(0).astype(int)
    
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    
    # Feature group columns
    wt_esm = [c for c in prot_mat.columns if c.startswith("esm_feat_") and int(c.split("_")[-1]) < 32 and c in num_cols_set]
    mut_esm = [c for c in prot_mat.columns if c.startswith("esm_feat_") and 32 <= int(c.split("_")[-1]) < 64 and c in num_cols_set]
    delta_esm = [c for c in prot_mat.columns if c.startswith("esm_feat_") and 64 <= int(c.split("_")[-1]) < 96 and c in num_cols_set]
    
    wt_energy = [c for c in prot_mat.columns if "WT" in c and any(k in c for k in ["E_elec", "E_vdw", "E_solv", "E_hbond"]) and c in num_cols_set]
    mut_energy = [c for c in prot_mat.columns if "MUT" in c and any(k in c for k in ["E_elec", "E_vdw", "E_solv", "E_hbond"]) and c in num_cols_set]
    delta_energy = [c for c in prot_mat.columns if "Delta_E" in c and c in num_cols_set]
    
    graph_cols = [c for c in prot_mat.columns if any(k in c for k in ["node_count", "edge_count", "avg_degree", "clustering_coefficient"]) and c in num_cols_set]
    delta_graph = [c for c in prot_mat.columns if any(k in c for k in ["delta_volume", "delta_graph_degree", "contacts_lost", "contacts_gained", "net_contact"]) and c in num_cols_set]
    
    bio_deltas = [c for c in prot_mat.columns if c.startswith("bio_") and c in num_cols_set]
    topo_cols = [c for c in prot_mat.columns if c.startswith("topo_") and c in num_cols_set]
    inter_cols = [c for c in prot_mat.columns if any(k in c for k in ["interface_", "buried_sasa", "dist_to_interface"]) and c in num_cols_set]
    
    # 1. WT vs MUT vs Delta configurations
    delta_configs = [
        ("WT_Features_Only", wt_esm + wt_energy + graph_cols),
        ("MUT_Features_Only", mut_esm + mut_energy + graph_cols),
        ("WT_Plus_MUT_Features", wt_esm + mut_esm + wt_energy + mut_energy + graph_cols),
        ("Directional_Delta_Only", delta_esm + delta_energy + delta_graph + bio_deltas),
        ("Full_WT_Plus_MUT_Plus_Delta", wt_esm + mut_esm + delta_esm + wt_energy + mut_energy + delta_energy + graph_cols + delta_graph + bio_deltas)
    ]
    
    # 2. 16 Modality Ablation Combinations
    modality_combos = [
        ("ESM_Only", wt_esm + mut_esm + delta_esm),
        ("Structure_Only", graph_cols + delta_graph),
        ("Energy_Only", wt_energy + mut_energy + delta_energy),
        ("Topology_Only", topo_cols),
        ("Biophysical_Only", bio_deltas),
        ("Contact_Changes_Only", [c for c in delta_graph if "contact" in c]),
        ("Delta_Only", delta_esm + delta_energy + delta_graph + bio_deltas),
        ("ESM_Plus_Structure", wt_esm + mut_esm + delta_esm + graph_cols + delta_graph),
        ("ESM_Plus_Energy", wt_esm + mut_esm + delta_esm + wt_energy + mut_energy + delta_energy),
        ("Structure_Plus_Energy", graph_cols + delta_graph + wt_energy + mut_energy + delta_energy),
        ("Structure_Plus_Interface", graph_cols + delta_graph + inter_cols),
        ("Structure_Plus_Energy_Plus_Interface", graph_cols + delta_graph + wt_energy + mut_energy + delta_energy + inter_cols),
        ("ESM_Plus_Structure_Plus_Energy_Plus_Interface", wt_esm + mut_esm + delta_esm + graph_cols + delta_graph + wt_energy + mut_energy + delta_energy + inter_cols),
        ("ALL_Multimodal", wt_esm + mut_esm + delta_esm + graph_cols + delta_graph + wt_energy + mut_energy + delta_energy + inter_cols + bio_deltas + topo_cols)
    ]
    
    all_experiments = [("DELTA_TRACK", name, cols) for name, cols in delta_configs] + \
                      [("MODALITY_ABLATION", name, cols) for name, cols in modality_combos]
                      
    ablation_rows = []
    
    for track_category, exp_name, cols in all_experiments:
        if not cols:
            continue
        X_tr = train_prot[cols].fillna(0.0).values
        X_bm = bench_prot[cols].fillna(0.0).values
        
        for model_name, model_fn in [("Ridge", lambda: Ridge(alpha=10.0)), ("RandomForest", lambda: RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1))]:
            # In-domain GroupKFold
            oof_preds = np.zeros(len(train_prot))
            for f in range(5):
                trn_idx = (train_prot["fold_b"] != f).values
                val_idx = (train_prot["fold_b"] == f).values
                sc = StandardScaler()
                X_tr_f = sc.fit_transform(X_tr[trn_idx])
                X_va_f = sc.transform(X_tr[val_idx])
                m = model_fn()
                m.fit(X_tr_f, y_train[trn_idx])
                oof_preds[val_idx] = m.predict(X_va_f)
                
            indomain_m = calc_metrics_and_ci(y_train, oof_preds)
            
            # Zero-shot Benchmark
            sc_full = StandardScaler()
            X_tr_sc = sc_full.fit_transform(X_tr)
            X_bm_sc = sc_full.transform(X_bm)
            m_full = model_fn()
            m_full.fit(X_tr_sc, y_train)
            bm_preds = m_full.predict(X_bm_sc)
            bm_m = calc_metrics_and_ci(y_bench, bm_preds)
            
            ablation_rows.append({
                "category": track_category,
                "experiment": exp_name,
                "model": model_name,
                "feature_count": len(cols),
                "indomain_group_r": indomain_m["pearson_r"],
                "indomain_group_r2": indomain_m["r2"],
                "indomain_group_r_sq": indomain_m["r_squared_pearson"],
                "indomain_group_mae": indomain_m["mae"],
                "indomain_group_rmse": indomain_m["rmse"],
                "indomain_r_ci_low": indomain_m["r_ci_low"],
                "indomain_r_ci_high": indomain_m["r_ci_high"],
                "zeroshot_benchmark_r": bm_m["pearson_r"],
                "zeroshot_benchmark_r2": bm_m["r2"],
                "zeroshot_benchmark_r_sq": bm_m["r_squared_pearson"],
                "zeroshot_benchmark_mae": bm_m["mae"],
                "zeroshot_benchmark_rmse": bm_m["rmse"],
                "zeroshot_r_ci_low": bm_m["r_ci_low"],
                "zeroshot_r_ci_high": bm_m["r_ci_high"]
            })
            
    df_abl = pd.DataFrame(ablation_rows)
    out_abl = f"{res_dir}/delta_ablation.csv"
    df_abl.to_csv(out_abl, index=False)
    print(f"Saved delta and modality ablation scorecard to {out_abl} ({len(df_abl)} evaluations)\n")
    return df_abl

if __name__ == "__main__":
    run_delta_ablation()
