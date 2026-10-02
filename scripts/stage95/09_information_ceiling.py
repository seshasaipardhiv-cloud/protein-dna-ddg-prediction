"""
Stage 95 - Script 09: Information-Ceiling Experiment (Ceilings A through G)
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate the information-ceiling progression across 7 policy regimes:
- Ceiling A: Stage 76 only (baseline prior)
- Ceiling B: Stage 94 only (unmodulated candidate)
- Ceiling C: Stage 94 + mutation-level gate (Stage 94 policy)
- Ceiling D: Stage 94 + complex-level transferability gate (G_meta only)
- Ceiling E: Stage 94 + complex-level + mechanism gates (G_meta * G_mech)
- Ceiling F: Stage 94 + complex gate + target-domain structural calibration (G_meta * G_domain)
- Ceiling G: Full Stage 95 (hierarchical complex * mechanism * domain + calibrated 3-action)

Outputs:
- results/stage95/STAGE95_INFORMATION_CEILING.csv
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

MECHANISMS = [
    'base_readout',
    'phosphate_contact',
    'packing_cavity',
    'electrostatic',
    'structural_coupling',
    'steric_disruption'
]

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 09: INFORMATION-CEILING EXPERIMENT")
    print("=" * 80)
    
    oof_s95_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    mut_path = "results/stage95/stage95_mutation_episodes.parquet"
    gates_path = "results/stage95/stage95_calibrated_gates.parquet"
    s94_oof_path = "results/stage94/STAGE94_OOF_PREDICTIONS.csv"
    
    df_s95 = pd.read_csv(oof_s95_path)
    df_mut = pd.read_parquet(mut_path)
    df_gates = pd.read_parquet(gates_path)
    df_s94 = pd.read_csv(s94_oof_path)
    
    y_true = df_s95["y_true"].values
    y_s76 = df_s95["y_stage76"].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    
    # 1. Ceiling A: Stage 76 only
    pred_A = y_s76
    
    # 2. Ceiling B: Stage 94 only (unmodulated candidate)
    pred_B = y_s76 + df_s95["c_candidate"].values
    
    # 3. Ceiling C: Stage 94 + mutation-level gate (original Stage 94)
    pred_C = df_s94["y_stage94"].values
    
    # 4. Ceiling D: Stage 94 + complex-level transferability gate (G_meta only)
    c_D = df_s95["c_candidate"].values * df_s95["gate_meta"].values
    pred_D = y_s76 + c_D
    
    # 5. Ceiling E: Stage 94 + complex-level + mechanism gates (G_meta * G_mech)
    df_merged = pd.merge(df_mut, df_gates[["complex_id", "gate_Model_D_RandomForest"] + [f"gate_{m}" for m in MECHANISMS]], on="complex_id")
    c_E = np.zeros(len(df_merged))
    for m in MECHANISMS:
        c_E += df_merged["gate_Model_D_RandomForest"].values * df_merged[f"gate_{m}"].values * df_merged[f"c_{m}"].values
    pred_E = y_s76 + c_E
    
    # 6. Ceiling F: Stage 94 + complex gate + target-domain structural calibration (G_meta * G_domain)
    c_F = df_s95["c_candidate"].values * df_s95["G_C_raw"].values
    pred_F = y_s76 + c_F
    
    # 7. Ceiling G: Full Stage 95 (hierarchical complex * mechanism * domain + calibrated 3-action)
    pred_G = df_s95["y_stage95"].values
    
    ceilings = {
        "Ceiling_A_Stage76_Baseline": pred_A,
        "Ceiling_B_Stage94_Unmodulated": pred_B,
        "Ceiling_C_Stage94_MutationGate": pred_C,
        "Ceiling_D_Stage94_ComplexGate": pred_D,
        "Ceiling_E_Stage94_Complex_x_Mech": pred_E,
        "Ceiling_F_Stage94_DomainCalibrated": pred_F,
        "Ceiling_G_Full_Stage95": pred_G
    }
    
    records = []
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    
    for name, pred in ceilings.items():
        res = y_true - pred
        sse = float(np.sum(res ** 2))
        delta_sse = sse - sse_s76
        r2 = float(1.0 - sse / sst)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val, _ = pearsonr(y_true, pred)
        
        records.append({
            "ceiling": name,
            "sse": round(sse, 4),
            "delta_sse_vs_s76": round(delta_sse, 4),
            "r2": round(r2, 6),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
            "pearson_r": round(r_val, 4)
        })
        
    df_res = pd.DataFrame(records)
    out_csv = "results/stage95/STAGE95_INFORMATION_CEILING.csv"
    df_res.to_csv(out_csv, index=False)
    
    print("\n[INFORMATION-CEILING PROGRESSION]")
    print(df_res.to_string(index=False))
    print(f"\nSaved ceiling table: -> {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
