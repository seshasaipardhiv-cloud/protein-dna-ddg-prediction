#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 13: FORCE-FIELD SYSTEMATIC BIAS CORRECTION MODEL
Author: Antigravity AI
Date: October 2026

Mission:
Model and calibrate systematic force-field bias:
  - Bias Target: b(X) = E[y_experiment - y_FEP | X]
  - Systematic bias drivers:
      * Electrostatic overestimation in charge-changing mutations (Delta Q)
      * DNA phosphate screening as a function of interface distance
      * Dielectric shielding in buried vs solvent-exposed cavities
  - Evaluation protocol:
      Strict 5-fold GroupKFold by complex on the Active Development Physics set (N = 300).
      Calibrated Teacher: y_calibrated = y_FEP + b(X)

Output:
  - results/stage100/STAGE100_TEACHER_BIAS.csv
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
    print("STAGE 100 - SCRIPT 13: FORCE-FIELD SYSTEMATIC BIAS CORRECTION")
    print("=" * 80)
    
    fep_path = "results/stage100/STAGE100_FEP_RESULTS.parquet"
    tea_path = "results/stage100/STAGE100_TEACHER_DATASET.parquet"
    assert os.path.exists(fep_path), f"Missing {fep_path}"
    assert os.path.exists(tea_path), f"Missing {tea_path}"
    
    df_fep = pd.read_parquet(fep_path)
    df_tea = pd.read_parquet(tea_path)
    
    df_merged = pd.merge(df_fep, df_tea[["mutation_identifier", "y_true", "ctx_dna_min_distance", "ctx_pop_wt_mean_burial", "ctx_water_contacts_4A"]], on="mutation_identifier", how="left")
    n_act = len(df_merged)
    print(f"Training conditional force-field bias correction on {n_act} development mutations...")
    
    y_true = df_merged["y_true"].values
    y_fep = df_merged["ddg_fep_teacher"].values
    bias_target = y_true - y_fep
    complexes = df_merged["complex_id"].values
    
    # Feature inputs for bias learning
    d_q = df_merged["delta_charge"].values
    d_v = df_merged["delta_vol"].values / 50.0
    d_dna = df_merged["ctx_dna_min_distance"].values
    burial = df_merged["ctx_pop_wt_mean_burial"].values
    w_count = df_merged["ctx_water_contacts_4A"].values
    
    X_bias = np.column_stack([
        d_q,
        d_q / (d_dna + 1.0),       # DNA-shielded electrostatics
        d_v * (1.0 + burial),      # Cavity strain
        w_count * (1.0 - burial),  # Hydration desolvation
        y_fep                      # Raw magnitude
    ])
    
    # 5-fold GroupKFold CV by complex
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_bias, bias_target, groups=complexes))
    
    oof_bias = np.zeros(n_act)
    for tr_idx, val_idx in splits:
        X_tr, y_b_tr = X_bias[tr_idx], bias_target[tr_idx]
        X_val = X_bias[val_idx]
        
        scaler = StandardScaler().fit(X_tr)
        reg_b = Ridge(alpha=100.0).fit(scaler.transform(X_tr), y_b_tr)
        oof_bias[val_idx] = reg_b.predict(scaler.transform(X_val))
        
    y_calibrated = y_fep + oof_bias
    
    # Evaluate calibration impact
    err_raw = y_true - y_fep
    err_cal = y_true - y_calibrated
    
    sse_raw = float(np.sum(err_raw ** 2))
    sse_cal = float(np.sum(err_cal ** 2))
    rmse_raw = float(np.sqrt(np.mean(err_raw ** 2)))
    rmse_cal = float(np.sqrt(np.mean(err_cal ** 2)))
    mae_raw = float(np.mean(np.abs(err_raw)))
    mae_cal = float(np.mean(np.abs(err_cal)))
    r_raw = float(pearsonr(y_true, y_fep)[0])
    r_cal = float(pearsonr(y_true, y_calibrated)[0])
    
    print("\nForce-Field Bias Calibration Results (5-Fold GroupKFold):")
    print(f"  - Raw FEP Teacher SSE:        {sse_raw:.4f} (RMSE: {rmse_raw:.4f}, MAE: {mae_raw:.4f}, r: {r_raw:.4f})")
    print(f"  - Calibrated Teacher SSE:     {sse_cal:.4f} (RMSE: {rmse_cal:.4f}, MAE: {mae_cal:.4f}, r: {r_cal:.4f})")
    print(f"  - SSE Reduction:              {sse_raw - sse_cal:.4f} ({(sse_raw - sse_cal)/sse_raw*100:.1f}%)")
    
    df_bias = pd.DataFrame({
        "mutation_identifier": df_merged["mutation_identifier"],
        "complex_id": df_merged["complex_id"],
        "wild_type": df_merged["wild_type"],
        "mutant": df_merged["mutant"],
        "y_true": y_true,
        "y_fep_raw": y_fep,
        "predicted_bias": oof_bias,
        "y_fep_calibrated": y_calibrated,
        "residual_calibrated": err_cal
    })
    
    out_path = "results/stage100/STAGE100_TEACHER_BIAS.csv"
    df_bias.to_csv(out_path, index=False)
    print(f"Saved bias calibration report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
