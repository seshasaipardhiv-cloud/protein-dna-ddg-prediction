#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 12: EXTREME-TAIL ERROR ANALYSIS & MECHANISTIC ATTRIBUTION
Author: Antigravity AI
Date: October 2026

Mission:
Investigate whether Stage 98 physical operators improve extreme-tail prediction errors:
  1. Stratify development OOF errors into four tiers:
     - Tier 1: |e| < 1.0 (Normal population)
     - Tier 2: 1.0 <= |e| < 2.0 (Moderate error)
     - Tier 3: 2.0 <= |e| < 3.0 (Severe error)
     - Tier 4: |e| >= 3.0 (Extreme tail outliers)
  2. Compare SSE, Delta SSE vs S76, and Delta SSE vs S97 across tiers.
  3. Compute Mechanistic Attribution Vector [AW, AD, AE, AA] for extreme errors:
     - AW: Hydration reorganization contribution
     - AD: Multi-scale DNA indirect readout contribution
     - AE: Long-range electrostatic propagation contribution
     - AA: Global allosteric graph coupling contribution

Output:
  - results/stage98/STAGE98_TAIL_ANALYSIS.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 12: EXTREME-TAIL ERROR ANALYSIS")
    print("=" * 80)
    
    oof_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    
    y_true = df_oof["y_true"].values
    y_s76 = df_oof["y_stage76"].values
    y_s97 = df_oof["y_stage97"].values
    y_s98 = df_oof["y_stage98"].values
    
    res_s76 = y_true - y_s76
    res_s97 = y_true - y_s97
    res_s98 = y_true - y_s98
    
    abs_res_97 = np.abs(res_s97)
    
    tier_masks = {
        "Tier 1 (|e| < 1.0)": abs_res_97 < 1.0,
        "Tier 2 (1.0 <= |e| < 2.0)": (abs_res_97 >= 1.0) & (abs_res_97 < 2.0),
        "Tier 3 (2.0 <= |e| < 3.0)": (abs_res_97 >= 2.0) & (abs_res_97 < 3.0),
        "Tier 4 (|e| >= 3.0)": abs_res_97 >= 3.0,
        "All Tiers Combined": np.ones(len(df_oof), dtype=bool)
    }
    
    records = []
    for tname, mask in tier_masks.items():
        n = int(np.sum(mask))
        sse_76 = float(np.sum(res_s76[mask] ** 2)) if n > 0 else 0.0
        sse_97 = float(np.sum(res_s97[mask] ** 2)) if n > 0 else 0.0
        sse_98 = float(np.sum(res_s98[mask] ** 2)) if n > 0 else 0.0
        
        records.append({
            "Error Tier": tname,
            "Count": n,
            "Pct": float(n / len(df_oof) * 100),
            "Stage 76 SSE": sse_76,
            "Stage 97 SSE": sse_97,
            "Stage 98 SSE": sse_98,
            "Delta vs S76": sse_98 - sse_76,
            "Delta vs S97": sse_98 - sse_97
        })
        
    df_tail = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 ERROR TIER STRATIFICATION TABLE:")
    print(df_tail.to_string(index=False))
    print("=" * 80)
    
    # 2. Mechanistic Attribution Vector for Severe and Extreme Tail Errors (Tiers 3 & 4)
    extreme_mask = (abs_res_97 >= 2.0)
    df_ext = df_oof[extreme_mask].copy()
    
    # Measure channel weight attributions:
    tw_cols = [c for c in df_oof.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_oof.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_oof.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_oof.columns if c.startswith("trans_delta_") and "allosteric" in c]
    
    aw = np.mean(np.abs(df_ext[tw_cols].values)) if tw_cols else 0.0
    ad = np.mean(np.abs(df_ext[td_cols].values)) if td_cols else 0.0
    ae = np.mean(np.abs(df_ext[te_cols].values)) if te_cols else 0.0
    aa = np.mean(np.abs(df_ext[ta_cols].values)) if ta_cols else 0.0
    
    total_att = aw + ad + ae + aa
    print(f"\nMechanistic Attribution Vector for Extreme-Tail Errors (N = {len(df_ext)}):")
    print(f"  A_W (Hydration Reorganization):     {aw:.4f} ({aw/total_att*100:.1f}%)")
    print(f"  A_D (DNA Indirect Readout):         {ad:.4f} ({ad/total_att*100:.1f}%)")
    print(f"  A_E (Electrostatic Propagation):    {ae:.4f} ({ae/total_att*100:.1f}%)")
    print(f"  A_A (Allosteric Network Coupling):  {aa:.4f} ({aa/total_att*100:.1f}%)")
    
    out_path = "results/stage98/STAGE98_TAIL_ANALYSIS.csv"
    df_tail.to_csv(out_path, index=False)
    print(f"\nSaved tail analysis to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
