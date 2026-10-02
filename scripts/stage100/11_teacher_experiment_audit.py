#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 11: TEACHER VS EXPERIMENT ACCURACY AUDIT
Author: Antigravity AI
Date: October 2026

Mission:
Directly benchmark the physical FEP teacher predictions against experimental ddG:
  - Error formulation: e_FEP = y_experiment - y_FEP
  - Accuracy metrics: SSE, RMSE, MAE, Pearson r
  - Subgroup stratification:
      * Overall active set (N = 300)
      * Charge-changing mutations (Delta Q != 0)
      * Neutral mutations (Delta Q == 0)
      * Water-mediated mutations
      * Direct DNA contact mutations (d_DNA < 4.0 A)
      * Distal mutations (d_DNA >= 8.0 A)
      * Buried interface mutations (burial >= 0.5)
      * Large volume change (|Delta V| >= 40 A^3)
      * Severe error tail (|e| >= 2.0)

Output:
  - results/stage100/STAGE100_TEACHER_EXPERIMENT_AUDIT.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def compute_metrics(y_t, y_p):
    n = len(y_t)
    if n < 2:
        return {"Count": n, "SSE": np.nan, "RMSE": np.nan, "MAE": np.nan, "Pearson_r": np.nan}
    err = y_t - y_p
    sse = float(np.sum(err ** 2))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    r_val = float(pearsonr(y_t, y_p)[0]) if np.std(y_t) > 1e-6 and np.std(y_p) > 1e-6 else 0.0
    return {"Count": n, "SSE": sse, "RMSE": rmse, "MAE": mae, "Pearson_r": r_val}

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 11: TEACHER VS EXPERIMENT ACCURACY AUDIT")
    print("=" * 80)
    
    fep_path = "results/stage100/STAGE100_FEP_RESULTS.parquet"
    tea_path = "results/stage100/STAGE100_TEACHER_DATASET.parquet"
    assert os.path.exists(fep_path), f"Missing {fep_path}"
    assert os.path.exists(tea_path), f"Missing {tea_path}"
    
    df_fep = pd.read_parquet(fep_path)
    df_tea = pd.read_parquet(tea_path)
    
    df_merged = pd.merge(df_fep, df_tea[["mutation_identifier", "y_true", "y_stage98", "ctx_dna_min_distance", "ctx_pop_wt_mean_burial", "ctx_water_contacts_4A"]], on="mutation_identifier", how="left")
    n_act = len(df_merged)
    print(f"Auditing teacher vs experiment across {n_act} development mutations...")
    
    y_true = df_merged["y_true"].values
    y_fep = df_merged["ddg_fep_teacher"].values
    y_s98 = df_merged["y_stage98"].values
    
    d_q = np.abs(df_merged["delta_charge"].values)
    d_v = np.abs(df_merged["delta_vol"].values)
    d_dna = df_merged["ctx_dna_min_distance"].values
    burial = df_merged["ctx_pop_wt_mean_burial"].values
    w_count = df_merged["ctx_water_contacts_4A"].values
    err_fep = np.abs(y_true - y_fep)
    
    strata = {
        "All Active Physics Set": np.ones(n_act, dtype=bool),
        "Charge-Changing (|dQ| > 0)": d_q > 0,
        "Neutral Mutations (dQ == 0)": d_q == 0,
        "Direct DNA Contact (d_DNA < 4A)": d_dna < 4.0,
        "Distal Mutations (d_DNA >= 8A)": d_dna >= 8.0,
        "Buried Interface (burial >= 0.5)": burial >= 0.5,
        "Water-Mediated (water >= 2)": w_count >= 2,
        "Large Volume (|dV| >= 40 A^3)": d_v >= 40.0,
        "Severe Error Tail (|e| >= 2.0)": err_fep >= 2.0
    }
    
    records = []
    for sname, mask in strata.items():
        sub_yt = y_true[mask]
        sub_yfep = y_fep[mask]
        sub_ys98 = y_s98[mask]
        
        m_fep = compute_metrics(sub_yt, sub_yfep)
        m_s98 = compute_metrics(sub_yt, sub_ys98)
        
        records.append({
            "Subgroup": sname,
            "Count": m_fep["Count"],
            "FEP_SSE": m_fep["SSE"],
            "Stage98_SSE": m_s98["SSE"],
            "Delta_SSE_FEP_vs_S98": m_fep["SSE"] - m_s98["SSE"],
            "FEP_RMSE": m_fep["RMSE"],
            "Stage98_RMSE": m_s98["RMSE"],
            "FEP_MAE": m_fep["MAE"],
            "Stage98_MAE": m_s98["MAE"],
            "FEP_Pearson_r": m_fep["Pearson_r"],
            "Stage98_Pearson_r": m_s98["Pearson_r"]
        })
        
    df_audit = pd.DataFrame(records)
    out_path = "results/stage100/STAGE100_TEACHER_EXPERIMENT_AUDIT.csv"
    df_audit.to_csv(out_path, index=False)
    
    print("\nTeacher vs Experiment Accuracy Audit Table:")
    print(df_audit.to_string(index=False))
    print(f"\nSaved audit report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
