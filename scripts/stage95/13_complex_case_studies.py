"""
Stage 95 - Script 13: Complex-Level Case Studies & Tier Utility Analysis
Author: Antigravity AI
Date: October 2026

Mission:
Generate comprehensive complex-by-complex case studies across all 258 development complexes:
1. Reports for each complex:
   - Complex ID, PDB ID, mutation count
   - Transfer gates: G_meta, G_domain, G_C_effective, action_state
   - Stage 76 SSE vs Stage 95 SSE (Delta SSE)
   - Utility across error tiers: normal, moderate, strong, extreme
   - Tail suppression metrics: whether unsafe tail transport was prevented
2. Outputs:
   - results/stage95/STAGE95_COMPLEX_CASES.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 13: COMPLEX-LEVEL CASE STUDIES & TIER UTILITY")
    print("=" * 80)
    
    oof_path = "results/stage95/STAGE95_OOF_PREDICTIONS.csv"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    df = pd.read_csv(oof_path)
    
    # Tier classification
    abs_res = np.abs(df["residual_s76"].values)
    tiers = []
    for r in abs_res:
        if r < 0.5:
            tiers.append("normal")
        elif r < 1.0:
            tiers.append("moderate")
        elif r < 2.0:
            tiers.append("strong")
        else:
            tiers.append("extreme")
    df["tier"] = tiers
    
    cases = []
    for comp_id, group in df.groupby("complex_id"):
        yt = group["y_true"].values
        s76 = group["y_stage76"].values
        s95 = group["y_stage95"].values
        
        sse76 = float(np.sum((yt - s76) ** 2))
        sse95 = float(np.sum((yt - s95) ** 2))
        delta_sse = sse95 - sse76
        
        # Tier utilities
        u_normal = float(np.sum((yt[group["tier"] == "normal"] - s76[group["tier"] == "normal"])**2) - 
                         np.sum((yt[group["tier"] == "normal"] - s95[group["tier"] == "normal"])**2)) if np.any(group["tier"] == "normal") else 0.0
                         
        u_moderate = float(np.sum((yt[group["tier"] == "moderate"] - s76[group["tier"] == "moderate"])**2) - 
                           np.sum((yt[group["tier"] == "moderate"] - s95[group["tier"] == "moderate"])**2)) if np.any(group["tier"] == "moderate") else 0.0
                           
        u_strong = float(np.sum((yt[group["tier"] == "strong"] - s76[group["tier"] == "strong"])**2) - 
                         np.sum((yt[group["tier"] == "strong"] - s95[group["tier"] == "strong"])**2)) if np.any(group["tier"] == "strong") else 0.0
                         
        u_extreme = float(np.sum((yt[group["tier"] == "extreme"] - s76[group["tier"] == "extreme"])**2) - 
                          np.sum((yt[group["tier"] == "extreme"] - s95[group["tier"] == "extreme"])**2)) if np.any(group["tier"] == "extreme") else 0.0
                          
        wins = int(np.sum((yt - s95)**2 < (yt - s76)**2))
        n_mut = len(group)
        
        g_meta = float(group["gate_meta"].iloc[0])
        g_dom = float(group["gate_domain"].iloc[0])
        g_eff = float(group["G_C_effective"].iloc[0])
        act = str(group["action_state"].iloc[0])
        
        cases.append({
            "complex_id": comp_id,
            "pdb_id": comp_id[:4].upper(),
            "n_mutations": n_mut,
            "action_state": act,
            "gate_meta": round(g_meta, 4),
            "gate_domain": round(g_dom, 4),
            "gate_effective": round(g_eff, 4),
            "sse_stage76": round(sse76, 4),
            "sse_stage95": round(sse95, 4),
            "delta_sse": round(delta_sse, 4),
            "win_rate": round(wins / n_mut, 4),
            "utility_normal_tier": round(u_normal, 4),
            "utility_moderate_tier": round(u_moderate, 4),
            "utility_strong_tier": round(u_strong, 4),
            "utility_extreme_tier": round(u_extreme, 4)
        })
        
    df_cases = pd.DataFrame(cases).sort_values(by="delta_sse")
    out_csv = "results/stage95/STAGE95_COMPLEX_CASES.csv"
    df_cases.to_csv(out_csv, index=False)
    
    print("\n[TOP 5 LARGEST BENEFITING COMPLEXES IN STAGE 95]")
    print(df_cases.head(5)[["complex_id", "n_mutations", "action_state", "gate_effective", "sse_stage76", "sse_stage95", "delta_sse", "win_rate"]].to_string(index=False))
    
    print("\n[TOP 5 LARGEST HURT COMPLEXES IN STAGE 95]")
    print(df_cases.tail(5)[["complex_id", "n_mutations", "action_state", "gate_effective", "sse_stage76", "sse_stage95", "delta_sse", "win_rate"]].to_string(index=False))
    
    # Cases with extreme errors
    has_ext = df_cases[df_cases["utility_extreme_tier"] != 0.0]
    print(f"\nComplexes with extreme-tier mutations: {len(has_ext)}")
    print(f"  Extreme utility positive (improved): {np.sum(has_ext['utility_extreme_tier'] > 0)}")
    print(f"  Extreme utility negative (degraded): {np.sum(has_ext['utility_extreme_tier'] < 0)}")
    print(f"  Net extreme tier delta SSE:          {np.sum(has_ext['utility_extreme_tier']):+.4f}")
    
    print(f"\nSaved complex case studies: -> {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
