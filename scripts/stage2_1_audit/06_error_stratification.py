"""
06_error_stratification.py
Partitions prediction errors across:
  - Modality: Protein vs DNA
  - Energetics: Stabilizing (ddg < 0) vs Destabilizing (ddg > 0)
  - Magnitude: Small (|ddg| <= 1.0) vs Large (|ddg| > 1.0)
  - Structural Location: Interface Core (<4A) vs Rim (4-8A) vs Non-interface
  - Contact Density: High vs Low
  - Mutation Types: Proline, Glycine, Charge-reversal, Aromatic
  - Clashes: Clash-increasing vs Clash-neutral/decreasing
Generates:
  results/stage2_1/error_stratification.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def safe_r(y_t, y_p):
    if len(y_t) < 3:
        return 0.0
    s_t = np.std(y_t)
    s_p = np.std(y_p)
    if s_t < 1e-9 or s_p < 1e-9:
        return 0.0
    r, _ = pearsonr(y_t, y_p)
    return float(r) if np.isfinite(r) else 0.0

def safe_r2(y_t, y_p):
    if len(y_t) < 2:
        return 0.0
    sst = np.sum((y_t - np.mean(y_t))**2)
    if sst < 1e-9:
        return 0.0
    sse = np.sum((y_t - y_p)**2)
    val = 1.0 - (sse / sst)
    return float(val) if np.isfinite(val) else -99.0

def run_error_stratification():
    print("=== [STAGE 2.1 - STEP 06] Error Stratification & Failure Mode Forensics ===")
    res_dir = "results/stage2_1"
    os.makedirs(res_dir, exist_ok=True)
    
    # 1. Load protein features
    prot_mat = pd.read_parquet("data/unified_2026/stage2/protein/protein_mutation_features.parquet")
    
    train_prot = prot_mat[~prot_mat["is_benchmark"]].copy()
    bench_prot = prot_mat[prot_mat["is_benchmark"]].copy()
    
    y_train = train_prot["normalized_ddg_median"].values
    y_bench = bench_prot["normalized_ddg_median"].values
    
    # Train primary models:
    # Model 1: Biophysical Huber
    bio_cols = [c for c in prot_mat.columns if c.startswith("bio_")]
    sc_bio = StandardScaler()
    X_tr_bio = sc_bio.fit_transform(train_prot[bio_cols].fillna(0.0).values)
    X_bm_bio = sc_bio.transform(bench_prot[bio_cols].fillna(0.0).values)
    
    m_bio = HuberRegressor(alpha=1.0)
    m_bio.fit(X_tr_bio, y_train)
    p_bm_bio = m_bio.predict(X_bm_bio)
    
    # Model 2: Multimodal RF
    num_cols_set = set(prot_mat.select_dtypes(include=[np.number]).columns)
    feat_cols = [c for c in prot_mat.columns if any(c.startswith(k) for k in ["esm_", "bio_", "topo_"]) and c in num_cols_set]
    sc_all = StandardScaler()
    X_tr_all = sc_all.fit_transform(train_prot[feat_cols].fillna(0.0).values)
    X_bm_all = sc_all.transform(bench_prot[feat_cols].fillna(0.0).values)
    
    m_rf = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=2026, n_jobs=-1)
    m_rf.fit(X_tr_all, y_train)
    p_bm_rf = m_rf.predict(X_bm_all)
    
    bench_prot["pred_bio_huber"] = p_bm_bio
    bench_prot["pred_multimodal_rf"] = p_bm_rf
    bench_prot["error_bio"] = np.abs(p_bm_bio - y_bench)
    bench_prot["error_rf"] = np.abs(p_bm_rf - y_bench)
    bench_prot["residual_bio"] = p_bm_bio - y_bench
    bench_prot["residual_rf"] = p_bm_rf - y_bench
    
    # Define Strata
    strata_definitions = {}
    
    # Global
    strata_definitions["All_Benchmark_976"] = np.ones(len(bench_prot), dtype=bool)
    
    # Energetics
    strata_definitions["Stabilizing_ddg_neg"] = y_bench < 0.0
    strata_definitions["Destabilizing_ddg_pos"] = y_bench > 0.0
    strata_definitions["Near_Neutral_abs_le_0_5"] = np.abs(y_bench) <= 0.5
    
    # Magnitude
    strata_definitions["Small_Magnitude_abs_le_1_0"] = np.abs(y_bench) <= 1.0
    strata_definitions["Large_Magnitude_abs_gt_1_0"] = np.abs(y_bench) > 1.0
    strata_definitions["Extreme_Magnitude_abs_gt_2_0"] = np.abs(y_bench) > 2.0
    
    # Structural location
    if "topo_is_core" in bench_prot.columns:
        strata_definitions["Interface_Core"] = (bench_prot["topo_is_core"] == 1).values
        strata_definitions["Interface_Rim"] = (bench_prot["topo_is_rim"] == 1).values
        strata_definitions["Non_Interface"] = (bench_prot["topo_is_non_interface"] == 1).values
    
    # Contact density
    if "topo_interface_contact_density" in bench_prot.columns:
        med_dens = bench_prot["topo_interface_contact_density"].median()
        strata_definitions["High_Contact_Density"] = (bench_prot["topo_interface_contact_density"] >= med_dens).values
        strata_definitions["Low_Contact_Density"] = (bench_prot["topo_interface_contact_density"] < med_dens).values
        
    # Mutation chemistry
    basic_aa = set("KRH")
    acidic_aa = set("DE")
    aromatic_aa = set("FYW")
    
    def is_charge_reversal(row):
        wt, mut = str(row.get("wt_entity", "")), str(row.get("mut_entity", ""))
        return (wt in basic_aa and mut in acidic_aa) or (wt in acidic_aa and mut in basic_aa)
        
    def is_proline(row):
        return str(row.get("wt_entity", "")) == "P" or str(row.get("mut_entity", "")) == "P"
        
    def is_glycine(row):
        return str(row.get("wt_entity", "")) == "G" or str(row.get("mut_entity", "")) == "G"
        
    def is_aromatic(row):
        return str(row.get("wt_entity", "")) in aromatic_aa or str(row.get("mut_entity", "")) in aromatic_aa
        
    strata_definitions["Charge_Reversal"] = bench_prot.apply(is_charge_reversal, axis=1).values
    strata_definitions["Proline_Mutation"] = bench_prot.apply(is_proline, axis=1).values
    strata_definitions["Glycine_Mutation"] = bench_prot.apply(is_glycine, axis=1).values
    strata_definitions["Aromatic_Mutation"] = bench_prot.apply(is_aromatic, axis=1).values
    
    # Clashing
    if "clash_score_before" in bench_prot.columns and "clash_score_after" in bench_prot.columns:
        clash_diff = bench_prot["clash_score_after"] - bench_prot["clash_score_before"]
        strata_definitions["Clash_Increased"] = (clash_diff > 0.05).values
        strata_definitions["Clash_Neutral_or_Decreased"] = (clash_diff <= 0.05).values
        
    strata_rows = []
    
    for s_name, mask in strata_definitions.items():
        n_sub = int(mask.sum())
        if n_sub < 5:
            continue
            
        y_sub = y_bench[mask]
        p_bio_sub = p_bm_bio[mask]
        p_rf_sub = p_bm_rf[mask]
        
        # Stats for Huber Biophysical
        r_bio = safe_r(y_sub, p_bio_sub)
        r2_bio = safe_r2(y_sub, p_bio_sub)
        mae_bio = mean_absolute_error(y_sub, p_bio_sub)
        rmse_bio = np.sqrt(mean_squared_error(y_sub, p_bio_sub))
        bias_bio = np.mean(p_bio_sub - y_sub)
        
        # Stats for RF Multimodal
        r_rf = safe_r(y_sub, p_rf_sub)
        r2_rf = safe_r2(y_sub, p_rf_sub)
        mae_rf = mean_absolute_error(y_sub, p_rf_sub)
        rmse_rf = np.sqrt(mean_squared_error(y_sub, p_rf_sub))
        bias_rf = np.mean(p_rf_sub - y_sub)
        
        strata_rows.append({
            "stratum_name": s_name,
            "sample_count": n_sub,
            "fraction_of_benchmark": round(n_sub / len(bench_prot), 4),
            "mean_true_ddg": round(float(np.mean(y_sub)), 4),
            "std_true_ddg": round(float(np.std(y_sub)), 4),
            # Model 1: Bio Huber
            "bio_huber_r": round(r_bio, 4),
            "bio_huber_r2": round(r2_bio, 4),
            "bio_huber_mae": round(float(mae_bio), 4),
            "bio_huber_rmse": round(float(rmse_bio), 4),
            "bio_huber_bias": round(float(bias_bio), 4),
            # Model 2: Multimodal RF
            "multimodal_rf_r": round(r_rf, 4),
            "multimodal_rf_r2": round(r2_rf, 4),
            "multimodal_rf_mae": round(float(mae_rf), 4),
            "multimodal_rf_rmse": round(float(rmse_rf), 4),
            "multimodal_rf_bias": round(float(bias_rf), 4),
        })
        
    df_strata = pd.DataFrame(strata_rows)
    out_csv = f"{res_dir}/error_stratification.csv"
    df_strata.to_csv(out_csv, index=False)
    print(f"Saved error stratification to {out_csv} ({len(df_strata)} strata)")
    
    # Identify top 10 failure cases
    bench_prot["max_error"] = bench_prot[["error_bio", "error_rf"]].max(axis=1)
    top_failures = bench_prot.sort_values(by="max_error", ascending=False).head(10)
    top_failures_cols = ["mutation_id", "pdb_id", "wt_entity", "pos", "mut_entity", "normalized_ddg_median", "pred_bio_huber", "pred_multimodal_rf", "max_error"]
    avail_cols = [c for c in top_failures_cols if c in top_failures.columns]
    top_failures[avail_cols].to_csv(f"{res_dir}/top_10_failure_cases.csv", index=False)
    print(f"Saved top 10 failure cases to {res_dir}/top_10_failure_cases.csv\n")
    return df_strata

if __name__ == "__main__":
    run_error_stratification()
