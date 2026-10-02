#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 15: ERROR FORENSICS & SUBSET DECOMPOSITION
Author: Antigravity AI
Date: October 2026

Mission:
Forensic decomposition of prediction errors on Development cohort across:
  - Dominant Mechanism Classes (Base, Phosphate, Packing, Steric, Coupling, Water, DNA)
  - Conformer Stability Tiers (High, Moderate, Low R_transition)
  - DNA Groove Architectures (Major Groove, Minor Groove, Backbone)
  - Water Bridge Presence

Output:
  - results/stage97/STAGE97_ERROR_FORENSICS.csv
"""

import os
import json
import numpy as np
import pandas as pd

def slice_metrics(df_sub, cat_name, slice_name):
    n = len(df_sub)
    if n == 0:
        return None
    yt = df_sub["y_true"].values
    yb = df_sub["y_stage76"].values
    ym = df_sub["y_stage97"].values
    
    sb = float(np.sum((yt - yb) ** 2))
    sm = float(np.sum((yt - ym) ** 2))
    rmse_b = float(np.sqrt(np.mean((yt - yb) ** 2)))
    rmse_m = float(np.sqrt(np.mean((yt - ym) ** 2)))
    mae_b = float(np.mean(np.abs(yt - yb)))
    mae_m = float(np.mean(np.abs(yt - ym)))
    
    wins, losses = 0, 0
    for _, grp in df_sub.groupby("complex_id"):
        diff = np.sum((grp["y_true"] - grp["y_stage97"]) ** 2) - np.sum((grp["y_true"] - grp["y_stage76"]) ** 2)
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
            
    return {
        "forensic_category": cat_name,
        "subset_name": slice_name,
        "n_mutations": n,
        "n_complexes": len(df_sub["complex_id"].unique()),
        "sse_stage76": round(sb, 4),
        "sse_stage97": round(sm, 4),
        "delta_sse": round(sm - sb, 4),
        "rmse_stage76": round(rmse_b, 4),
        "rmse_stage97": round(rmse_m, 4),
        "mae_stage76": round(mae_b, 4),
        "mae_stage97": round(mae_m, 4),
        "complex_wins": wins,
        "complex_losses": losses
    }

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 15: ERROR FORENSICS & SUBSET DECOMPOSITION")
    print("=" * 80)
    
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    mech_path = "results/stage97/STAGE97_MECHANISM_CHANNELS.parquet"
    dna_path = "results/stage97/STAGE97_DNA_FLEXIBILITY.parquet"
    
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    assert os.path.exists(mech_path), f"Missing {mech_path}"
    assert os.path.exists(dna_path), f"Missing {dna_path}"
    
    df_oof = pd.read_csv(oof_path)
    df_mech = pd.read_parquet(mech_path)
    df_dna = pd.read_parquet(dna_path)
    
    df_mech_dev = df_mech[df_mech["cohort"] == "DEVELOPMENT"].reset_index(drop=True)
    df_dna_dev = df_dna[df_dna["cohort"] == "DEVELOPMENT"].reset_index(drop=True)
    
    df_oof["ctx_dna_groove_class"] = df_dna_dev["ctx_dna_groove_class"].values
    df_oof["ctx_r_transition_stability"] = df_mech_dev["ctx_r_transition_stability"].values
    
    records = []
    
    # 0. Overall
    records.append(slice_metrics(df_oof, "OVERALL", "Overall Development Cohort"))
    
    # 1. By Conformer Stability Tiers
    r_stab = df_oof["ctx_r_transition_stability"].values
    m_high_s = (r_stab >= 0.70)
    m_mod_s = (r_stab >= 0.45) & (r_stab < 0.70)
    m_low_s = (r_stab < 0.45)
    
    records.append(slice_metrics(df_oof[m_high_s], "CONFORMER_STABILITY", "High Stability (R >= 0.70)"))
    records.append(slice_metrics(df_oof[m_mod_s], "CONFORMER_STABILITY", "Moderate Stability (0.45 <= R < 0.70)"))
    records.append(slice_metrics(df_oof[m_low_s], "CONFORMER_STABILITY", "Low Stability (R < 0.45)"))
    
    # 2. By DNA Groove Architecture
    grv_code = df_oof["ctx_dna_groove_class"].values
    m_major = (grv_code == 1.0)
    m_minor = (grv_code == 0.5)
    m_bb = (grv_code == 0.0)
    
    records.append(slice_metrics(df_oof[m_major], "DNA_GROOVE", "Major Groove Architecture"))
    records.append(slice_metrics(df_oof[m_minor], "DNA_GROOVE", "Minor Groove Architecture"))
    records.append(slice_metrics(df_oof[m_bb], "DNA_GROOVE", "Backbone-Only Architecture"))
    
    # 3. By Dominant Mechanism Class
    mech_cols = [
        "mech_M1_base_readout", "mech_M2_phosphate_electrostatics", "mech_M3_packing_cavity",
        "mech_M4_hbond_steric", "mech_M5_structural_coupling", "mech_M6_water_mediated",
        "mech_M7_dna_flexibility"
    ]
    
    abs_mechs = np.abs(df_mech_dev[mech_cols].values)
    dom_mech_idx = np.argmax(abs_mechs, axis=1)
    
    mech_labels = [
        "M1: Base Readout", "M2: Phosphate/Electrostatics", "M3: Packing/Cavity",
        "M4: H-bond/Steric", "M5: Structural Coupling", "M6: Water-Mediated", "M7: DNA Flexibility"
    ]
    
    for i, lbl in enumerate(mech_labels):
        m_dom = (dom_mech_idx == i)
        records.append(slice_metrics(df_oof[m_dom], "DOMINANT_MECHANISM", lbl))
        
    clean_records = [r for r in records if r is not None]
    df_foren = pd.DataFrame(clean_records)
    
    print("\n[ERROR FORENSICS SUMMARY]")
    for _, r in df_foren.iterrows():
        print(f"  {r['subset_name']:34s} | N={r['n_mutations']:4d} | Delta SSE: {r['delta_sse']:+7.4f} | W/L: {r['complex_wins']:3d}/{r['complex_losses']:3d}")
        
    out_csv = "results/stage97/STAGE97_ERROR_FORENSICS.csv"
    df_foren.to_csv(out_csv, index=False)
    print(f"\nError forensics saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
