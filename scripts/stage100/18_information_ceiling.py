#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 18: PHYSICS-TEACHER INFORMATION CEILING & R^2=0.9 GAP ANALYSIS
Author: Antigravity AI
Date: October 2026

Mission:
Establish the progressive information origin across Ceilings A - G and analyze the R^2=0.9 gap:
  - Ceilings (Section 18):
      * Ceiling A: Stage 98 only (Champion Baseline)
      * Ceiling B: FEP/TI physics only (Raw uncalibrated teacher)
      * Ceiling C: Cheap physics only (electrostatic + contact proxy)
      * Ceiling D: Cheap physics + FEP
      * Ceiling E: FEP + Structural foundation representation
      * Ceiling F: FEP + Stage 98
      * Ceiling G: Full Physics Foundation Student (Stage 100)
  - Critical R^2 = 0.9 Information-Ceiling Gap Analysis (Section 46):
      * SST_ref = 1444.0118
      * SSE_0.9 = (1 - 0.9) * 1444.0118 = 144.4012
      * Gap = SSE_current - SSE_0.9
      * Recovered fraction = (SSE_98 - SSE_100) / (SSE_98 - 144.4012)

Output:
  - results/stage100/STAGE100_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 18: INFORMATION CEILING & R^2=0.9 GAP ANALYSIS")
    print("=" * 80)
    
    oof_path = "results/stage100/STAGE100_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    n_dev = len(df_oof)
    
    y_true = df_oof["y_true"].values
    y_s98 = df_oof["y_stage98"].values
    complexes = df_oof["complex_id"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    sse_09 = 144.4012  # Aspirational target SSE for R^2 = 0.90
    
    ceilings = [
        ("Ceiling A", "Stage 98 only (Frozen Champion)", y_s98),
        ("Ceiling B", "FEP/TI physics only", df_oof["phys_teacher_t3_fep_projected"].values),
        ("Ceiling C", "Cheap physics only (T1)", df_oof["phys_teacher_t1_inexpensive"].values),
        ("Ceiling D", "Cheap physics + FEP (T1 + T3)", 0.5 * (df_oof["phys_teacher_t1_inexpensive"].values + df_oof["phys_teacher_t3_fep_projected"].values)),
        ("Ceiling E", "FEP + Structural representation", y_s98 + df_oof["pred_model_d"].values),
        ("Ceiling F", "FEP + Stage 98 (Direct combination)", y_s98 + df_oof["pred_model_c"].values),
        ("Ceiling G", "Full Physics Foundation Student (Model G)", y_s98 + df_oof["pred_model_g"].values)
    ]
    
    records = []
    print("\nInformation Ceiling Progression:")
    for tag, desc, y_pred in ceilings:
        res = y_true - y_pred
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s98
        r2 = 1.0 - (sse / sst_dev)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
        
        # Gap to R^2 = 0.9 target
        gap_to_09 = sse - sse_09
        recovered_pct = (sse_s98 - sse) / (sse_s98 - sse_09) * 100.0 if sse_s98 > sse_09 else 0.0
        
        records.append({
            "Ceiling": tag,
            "Description": desc,
            "Dev_SSE": sse,
            "Delta_SSE_vs_S98": delta_sse,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson_r": r_val,
            "Gap_to_R2_0_9_SSE": gap_to_09,
            "Recovered_Fraction_Pct": recovered_pct
        })
        print(f"  {tag:10s} ({desc:38s}): Dev SSE = {sse:9.4f}, Delta = {delta_sse:+9.4f}, R2 = {r2:+.6f}, Gap = {gap_to_09:.1f}")
        
    df_ceil = pd.DataFrame(records)
    out_path = "results/stage100/STAGE100_INFORMATION_CEILING.csv"
    df_ceil.to_csv(out_path, index=False)
    
    print(f"\nSaved information ceiling report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
