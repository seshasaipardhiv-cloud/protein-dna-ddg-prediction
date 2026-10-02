#!/usr/bin/env python3
"""
STAGE 96 - STEP 16: ERROR FORENSICS ACROSS SUBSETS AND MECHANISMS
Detailed error analysis on Development OOF cohort across:
  - Stage 95 action states (BASE/Deferred, CORRECT, TAIL CORRECT)
  - Stage 76 error magnitude tiers (Small, Moderate, Large, Extreme)
  - Mechanism classes (Base, Phosphate, Packing, Electrostatic, Coupling, Steric)
  - Conformer stability tiers (High vs Low stability)
  - Structural domain support tiers (High, Moderate, Low support)
Outputs:
  - results/stage96/STAGE96_ERROR_FORENSICS.csv
"""

import os
import json
import numpy as np
import pandas as pd

def slice_metrics(df_slice, name, slice_type):
    n = len(df_slice)
    if n == 0:
        return None
    yt = df_slice["y_true"].values
    yb = df_slice["y_stage76"].values
    yp = df_slice["y_stage96"].values
    
    sse_b = float(np.sum((yt - yb) ** 2))
    sse_m = float(np.sum((yt - yp) ** 2))
    delta_sse = sse_m - sse_b
    rmse_b = float(np.sqrt(np.mean((yt - yb) ** 2)))
    rmse_m = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae_b = float(np.mean(np.abs(yt - yb)))
    mae_m = float(np.mean(np.abs(yt - yp)))
    
    # Complex wins/losses
    wins = 0
    losses = 0
    for _, grp in df_slice.groupby("complex_id"):
        sb = np.sum((grp["y_true"] - grp["y_stage76"]) ** 2)
        sm = np.sum((grp["y_true"] - grp["y_stage96"]) ** 2)
        if sm < sb - 1e-4:
            wins += 1
        elif sm > sb + 1e-4:
            losses += 1
            
    return {
        "slice_category": slice_type,
        "slice_name": name,
        "n_mutations": n,
        "n_complexes": len(df_slice["complex_id"].unique()),
        "sse_stage76": sse_b,
        "sse_stage96": sse_m,
        "delta_sse": delta_sse,
        "rmse_stage76": rmse_b,
        "rmse_stage96": rmse_m,
        "mae_stage76": mae_b,
        "mae_stage96": mae_m,
        "complex_wins": wins,
        "complex_losses": losses
    }

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 16: ERROR FORENSICS & SUBSET DECOMPOSITION")
    print("=" * 80)
    
    oof_path = "results/stage96/STAGE96_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df = pd.read_csv(oof_path)
    
    # Load Stage 95 OOF metadata for action states
    s95_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    df_s95 = pd.read_csv(s95_path)
    df["action_state_s95"] = df_s95["action_state"].values
    
    records = []
    
    # Overall
    records.append(slice_metrics(df, "Overall Development Cohort", "OVERALL"))
    
    # 1. By Stage 95 Action States
    for state in ["BASE", "CORRECT", "TAIL CORRECT"]:
        sub = df[df["action_state_s95"] == state]
        m = slice_metrics(sub, f"Stage 95: {state}", "STAGE95_ACTION_STATE")
        if m: records.append(m)
        
    # 2. By Stage 76 Error Magnitude Tiers
    abs_res = np.abs(df["y_true"] - df["y_stage76"])
    df["error_tier"] = pd.cut(
        abs_res,
        bins=[-np.inf, 0.5, 1.5, 2.5, np.inf],
        labels=["Small (|e| <= 0.5)", "Moderate (0.5 < |e| <= 1.5)", "Large (1.5 < |e| <= 2.5)", "Extreme (|e| > 2.5)"]
    )
    for tier in ["Small (|e| <= 0.5)", "Moderate (0.5 < |e| <= 1.5)", "Large (1.5 < |e| <= 2.5)", "Extreme (|e| > 2.5)"]:
        sub = df[df["error_tier"] == tier]
        m = slice_metrics(sub, f"Error Tier: {tier}", "ERROR_TIER")
        if m: records.append(m)
        
    # 3. By Conformer Stability Tiers
    w_struct = df["conf_stability_score"] * df["conf_contact_preservation_ratio"]
    df["stability_tier"] = pd.cut(
        w_struct,
        bins=[-np.inf, 0.6, 0.8, np.inf],
        labels=["Low Stability (< 0.6)", "Moderate Stability (0.6 - 0.8)", "High Stability (> 0.8)"]
    )
    for stab in ["Low Stability (< 0.6)", "Moderate Stability (0.6 - 0.8)", "High Stability (> 0.8)"]:
        sub = df[df["stability_tier"] == stab]
        m = slice_metrics(sub, f"Conformer: {stab}", "CONFORMER_STABILITY")
        if m: records.append(m)
        
    # 4. By Dominant Mechanism
    mech_cols = [
        "aux_mech_base_readout", "aux_mech_phosphate_contact", "aux_mech_packing_cavity",
        "aux_mech_electrostatic", "aux_mech_structural_coupling", "aux_mech_steric_disruption"
    ]
    for m_col in mech_cols:
        m_name = m_col.replace("aux_mech_", "")
        sub = df[df[m_col] > 0.5]
        m = slice_metrics(sub, f"Mechanism: {m_name}", "DOMINANT_MECHANISM")
        if m: records.append(m)
        
    df_forensics = pd.DataFrame(records)
    print("\n[ERROR FORENSICS SUMMARY]")
    for _, r in df_forensics.iterrows():
        print(f"  {r['slice_name']:38s} | N={r['n_mutations']:4d} | Delta SSE: {r['delta_sse']:+7.4f} | W/L: {r['complex_wins']:3d}/{r['complex_losses']:3d}")
        
    out_csv = "results/stage96/STAGE96_ERROR_FORENSICS.csv"
    df_forensics.to_csv(out_csv, index=False)
    print(f"\nError forensics saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
