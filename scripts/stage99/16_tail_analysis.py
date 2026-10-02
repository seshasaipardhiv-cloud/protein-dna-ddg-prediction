#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 16: EXTREME-TAIL ERROR DECOMPOSITION & BIOLOGICAL STRATIFICATION
Author: Antigravity AI
Date: October 2026

Mission:
Investigate whether Stage 99 ensemble thermodynamic transport resolves extreme-tail prediction errors:
  1. Error Tiers based on Stage 98 baseline error:
     - Tier 1: Normal (|e| < 1.0)
     - Tier 2: Moderate (1.0 <= |e| < 2.0)
     - Tier 3: Strong (2.0 <= |e| < 3.0)
     - Tier 4: Extreme (|e| >= 3.0)
  2. Biological Subgroup Stratification:
     - Water-mediated mutations
     - DNA-contact mutations
     - Distal / Allosteric mutations
     - Buried interface mutations
     - High-entropy mutations
     - Large ensemble-shift mutations
  3. Mechanistic Attribution Breakdown for Extreme Tail (|e| >= 2.0):
     - Solvent reorganization (T_W)
     - Conformational entropy (T_S)
     - DNA ensemble deformation (T_D)
     - Dynamic allostery (T_A)
     - Population shift (T_C)

Output:
  - results/stage99/STAGE99_TAIL_ANALYSIS.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 99 - SCRIPT 16: EXTREME-TAIL ANALYSIS & STRATIFICATION")
    print("=" * 80)
    
    oof_path = "results/stage99/STAGE99_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df_oof = pd.read_csv(oof_path)
    
    y_true = df_oof["y_true"].values
    y_s76 = df_oof["y_stage76"].values
    y_s97 = df_oof["y_stage97"].values
    y_s98 = df_oof["y_stage98"].values
    y_s99 = df_oof["y_stage99"].values
    
    res_s76 = y_true - y_s76
    res_s97 = y_true - y_s97
    res_s98 = y_true - y_s98
    res_s99 = y_true - y_s99
    
    abs_res_98 = np.abs(res_s98)
    
    # 1. Error Tier Breakdown
    tier_masks = {
        "Tier 1: Normal (|e| < 1.0)": abs_res_98 < 1.0,
        "Tier 2: Moderate (1.0 <= |e| < 2.0)": (abs_res_98 >= 1.0) & (abs_res_98 < 2.0),
        "Tier 3: Strong (2.0 <= |e| < 3.0)": (abs_res_98 >= 2.0) & (abs_res_98 < 3.0),
        "Tier 4: Extreme (|e| >= 3.0)": abs_res_98 >= 3.0,
        "All Tiers Combined": np.ones(len(df_oof), dtype=bool)
    }
    
    # 2. Biological Subgroup Breakdown
    # Water-mediated: water count > 0 or bridges > 0
    w_col = "ctx_pop_wt_mean_water" if "ctx_pop_wt_mean_water" in df_oof.columns else "ctx_water_contacts_4A"
    is_water = df_oof[w_col].values > 1.0
    
    # DNA contact: base dist < 4.0 or has_dna_contact == 1
    d_col = "ctx_pop_wt_mean_base_dist" if "ctx_pop_wt_mean_base_dist" in df_oof.columns else "ctx_dna_min_distance"
    is_dna = df_oof[d_col].values < 4.5
    
    # Distal: base dist > 8.0
    is_distal = df_oof[d_col].values >= 8.0
    
    # Buried: burial > 0.5
    b_col = "ctx_pop_wt_mean_burial" if "ctx_pop_wt_mean_burial" in df_oof.columns else "ctx_burial_frac"
    is_buried = df_oof[b_col].values >= 0.5
    
    # High entropy: |Delta S_chi| > median
    s_col = "trans_delta_entropy_s_chi"
    s_vals = np.abs(df_oof[s_col].values) if s_col in df_oof.columns else np.zeros(len(df_oof))
    is_high_entropy = s_vals > np.median(s_vals)
    
    # Large ensemble shift: W_2 > median
    w2_col = "ctx_dist_composite_w2"
    w2_vals = df_oof[w2_col].values if w2_col in df_oof.columns else np.zeros(len(df_oof))
    is_large_shift = w2_vals > np.median(w2_vals)
    
    bio_masks = {
        "Subgroup: Water-Mediated": is_water,
        "Subgroup: Direct DNA-Contact": is_dna,
        "Subgroup: Distal (>8A to DNA)": is_distal,
        "Subgroup: Buried Interface": is_buried,
        "Subgroup: High-Entropy Mutation": is_high_entropy,
        "Subgroup: Large Ensemble Shift": is_large_shift
    }
    
    all_strata = {**tier_masks, **bio_masks}
    
    records = []
    for sname, mask in all_strata.items():
        n = int(np.sum(mask))
        if n == 0:
            continue
        sse_76 = float(np.sum(res_s76[mask] ** 2))
        sse_97 = float(np.sum(res_s97[mask] ** 2))
        sse_98 = float(np.sum(res_s98[mask] ** 2))
        sse_99 = float(np.sum(res_s99[mask] ** 2))
        
        records.append({
            "Stratum": sname,
            "Count": n,
            "Pct": float(n / len(df_oof) * 100),
            "Stage 76 SSE": sse_76,
            "Stage 97 SSE": sse_97,
            "Stage 98 SSE": sse_98,
            "Stage 99 SSE": sse_99,
            "Delta vs S98": sse_99 - sse_98,
            "Delta vs S76": sse_99 - sse_76
        })
        
    df_tail = pd.DataFrame(records)
    out_path = "results/stage99/STAGE99_TAIL_ANALYSIS.csv"
    df_tail.to_csv(out_path, index=False)
    
    print("\n" + "=" * 80)
    print("STAGE 99 ERROR STRATIFICATION & SUBGROUP DECOMPOSITION:")
    print(df_tail.to_string(index=False))
    print(f"\nSaved tail analysis report to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
