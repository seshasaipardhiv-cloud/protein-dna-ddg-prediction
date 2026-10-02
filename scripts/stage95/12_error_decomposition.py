"""
Stage 95 - Script 12: Error Decomposition by Tier & Biological Mechanism
Author: Antigravity AI
Date: October 2026

Mission:
Analyze error decomposition across error severity tiers and biological mechanisms:
1. Error Tiers:
   - Normal Tier:   |residual_s76| < 0.5
   - Moderate Tier: 0.5 <= |residual_s76| < 1.0
   - Strong Tier:   1.0 <= |residual_s76| < 2.0
   - Extreme Tier:  |residual_s76| >= 2.0
2. Mechanism Slices:
   - Base Readout
   - Phosphate Contact
   - Packing / Cavity Creation
   - Electrostatic
   - Structural Coupling
   - Steric Disruption
   - Non-Interface
3. Outputs:
   - results/stage95/STAGE95_ERROR_DECOMPOSITION.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 12: ERROR DECOMPOSITION BY TIER & MECHANISM")
    print("=" * 80)
    
    oof_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    assert os.path.exists(feat_path), f"Missing {feat_path}"
    
    df_oof = pd.read_csv(oof_path)
    df_feat = pd.read_parquet(feat_path)
    
    # Merge mechanism flags
    mech_cols = [
        "mech_base_readout", "mech_phosphate_contact", "mech_packing_cavity",
        "mech_electrostatic", "mech_structural_coupling", "mech_steric_disruption",
        "mech_non_interface"
    ]
    df = pd.merge(df_oof, df_feat[["mutation_identifier"] + mech_cols], on="mutation_identifier")
    
    abs_res = np.abs(df["residual_s76"].values)
    
    # 1. Tier Assignment
    tiers = []
    for r in abs_res:
        if r < 0.5:
            tiers.append("Normal (|e| < 0.5)")
        elif r < 1.0:
            tiers.append("Moderate (0.5 <= |e| < 1.0)")
        elif r < 2.0:
            tiers.append("Strong (1.0 <= |e| < 2.0)")
        else:
            tiers.append("Extreme (|e| >= 2.0)")
    df["error_tier"] = tiers
    
    records = []
    
    # A. Overall Cohort
    y_true = df["y_true"].values
    y_s76 = df["y_stage76"].values
    y_s95 = df["y_stage95"].values
    
    records.append({
        "category": "ALL_MUTATIONS",
        "slice": "All Mutations",
        "n_mutations": len(df),
        "sse_stage76": round(float(np.sum((y_true - y_s76)**2)), 4),
        "sse_stage95": round(float(np.sum((y_true - y_s95)**2)), 4),
        "delta_sse": round(float(np.sum((y_true - y_s95)**2) - np.sum((y_true - y_s76)**2)), 4),
        "mae_stage76": round(float(np.mean(np.abs(y_true - y_s76))), 4),
        "mae_stage95": round(float(np.mean(np.abs(y_true - y_s95))), 4),
        "delta_mae": round(float(np.mean(np.abs(y_true - y_s95)) - np.mean(np.abs(y_true - y_s76))), 4),
        "win_rate": round(float(np.mean((y_true - y_s95)**2 < (y_true - y_s76)**2)), 4)
    })
    
    # B. By Error Tier
    for tier in ["Normal (|e| < 0.5)", "Moderate (0.5 <= |e| < 1.0)", "Strong (1.0 <= |e| < 2.0)", "Extreme (|e| >= 2.0)"]:
        sub = df[df["error_tier"] == tier]
        yt = sub["y_true"].values
        s76 = sub["y_stage76"].values
        s95 = sub["y_stage95"].values
        sse76 = float(np.sum((yt - s76)**2))
        sse95 = float(np.sum((yt - s95)**2))
        mae76 = float(np.mean(np.abs(yt - s76)))
        mae95 = float(np.mean(np.abs(yt - s95)))
        records.append({
            "category": "ERROR_TIER",
            "slice": tier,
            "n_mutations": len(sub),
            "sse_stage76": round(sse76, 4),
            "sse_stage95": round(sse95, 4),
            "delta_sse": round(sse95 - sse76, 4),
            "mae_stage76": round(mae76, 4),
            "mae_stage95": round(mae95, 4),
            "delta_mae": round(mae95 - mae76, 4),
            "win_rate": round(float(np.mean((yt - s95)**2 < (yt - s76)**2)), 4)
        })
        
    # C. By Biological Mechanism Slice
    for m in mech_cols:
        sub = df[df[m] == 1]
        yt = sub["y_true"].values
        s76 = sub["y_stage76"].values
        s95 = sub["y_stage95"].values
        sse76 = float(np.sum((yt - s76)**2))
        sse95 = float(np.sum((yt - s95)**2))
        mae76 = float(np.mean(np.abs(yt - s76)))
        mae95 = float(np.mean(np.abs(yt - s95)))
        records.append({
            "category": "MECHANISM",
            "slice": m.replace("mech_", ""),
            "n_mutations": len(sub),
            "sse_stage76": round(sse76, 4),
            "sse_stage95": round(sse95, 4),
            "delta_sse": round(sse95 - sse76, 4),
            "mae_stage76": round(mae76, 4),
            "mae_stage95": round(mae95, 4),
            "delta_mae": round(mae95 - mae76, 4),
            "win_rate": round(float(np.mean((yt - s95)**2 < (yt - s76)**2)), 4)
        })
        
    # D. By Action State
    for act in ["BASELINE", "PARTIAL_CORRECTION", "FULL_CORRECTION"]:
        sub = df[df["action_state"] == act]
        yt = sub["y_true"].values
        s76 = sub["y_stage76"].values
        s95 = sub["y_stage95"].values
        sse76 = float(np.sum((yt - s76)**2))
        sse95 = float(np.sum((yt - s95)**2))
        mae76 = float(np.mean(np.abs(yt - s76)))
        mae95 = float(np.mean(np.abs(yt - s95)))
        records.append({
            "category": "ACTION_STATE",
            "slice": act,
            "n_mutations": len(sub),
            "sse_stage76": round(sse76, 4),
            "sse_stage95": round(sse95, 4),
            "delta_sse": round(sse95 - sse76, 4),
            "mae_stage76": round(mae76, 4),
            "mae_stage95": round(mae95, 4),
            "delta_mae": round(mae95 - mae76, 4),
            "win_rate": round(float(np.mean((yt - s95)**2 < (yt - s76)**2)), 4)
        })
        
    df_decomp = pd.DataFrame(records)
    out_csv = "results/stage95/STAGE95_ERROR_DECOMPOSITION.csv"
    df_decomp.to_csv(out_csv, index=False)
    
    print("\n[STAGE 95 ERROR DECOMPOSITION SUMMARY]")
    print(df_decomp.to_string(index=False))
    print(f"\nSaved decomposition table: -> {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
