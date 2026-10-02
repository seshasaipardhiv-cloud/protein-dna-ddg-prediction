#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 14: MANDATORY BIOLOGICAL STRATIFICATION
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate Development cohort predictions across biological subsets:
  1. DNA Interaction Proximity:
     - Direct Base Contact (min_base_dist <= 3.5 A)
     - Phosphate Contact (min_phos_dist <= 3.5 A)
     - Indirect DNA Contact (3.5 < min_dist <= 6.0 A)
     - Distal Non-Interface (min_dist > 6.0 A)
  2. Solvent Exposure & Burial:
     - Buried Core (burial_frac >= 0.70)
     - Partially Buried (0.30 <= burial_frac < 0.70)
     - Solvent-Exposed (burial_frac < 0.30)
  3. Hydration Rewiring:
     - Water-Mediated Interface Bridge (ctx_water_dna_bridges > 0)
     - Dry Interface (ctx_water_dna_bridges == 0)
  4. Electrostatic Transition:
     - Charge Altering (|delta_charge| >= 1.0)
     - Charge Neutral (delta_charge == 0.0)

Output:
  - results/stage97/STAGE97_BIOLOGICAL_STRATIFICATION.csv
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
    
    # Complex wins/losses
    wins, losses = 0, 0
    for _, grp in df_sub.groupby("complex_id"):
        diff = np.sum((grp["y_true"] - grp["y_stage97"]) ** 2) - np.sum((grp["y_true"] - grp["y_stage76"]) ** 2)
        if diff < -1e-4:
            wins += 1
        elif diff > 1e-4:
            losses += 1
            
    return {
        "stratification_category": cat_name,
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
    print("STAGE 97 - STEP 14: MANDATORY BIOLOGICAL STRATIFICATION")
    print("=" * 80)
    
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    water_path = "results/stage97/STAGE97_WATER_GRAPH.parquet"
    
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    assert os.path.exists(water_path), f"Missing {water_path}"
    
    df_oof = pd.read_csv(oof_path)
    df_water = pd.read_parquet(water_path)
    df_water_dev = df_water[df_water["cohort"] == "DEVELOPMENT"].reset_index(drop=True)
    
    df_oof["ctx_water_dna_bridges"] = df_water_dev["ctx_water_dna_bridges"].values
    
    records = []
    
    # 0. Overall
    records.append(slice_metrics(df_oof, "OVERALL", "Overall Development Cohort"))
    
    # 1. DNA Interaction Proximity
    d_base = df_oof["ctx_min_base_dist"].values
    d_phos = df_oof["ctx_min_phos_dist"].values
    d_min = np.minimum(d_base, d_phos)
    
    m_base = (d_base <= 3.5)
    m_phos = (~m_base) & (d_phos <= 3.5)
    m_indirect = (~m_base) & (~m_phos) & (d_min <= 6.0)
    m_distal = (d_min > 6.0)
    
    records.append(slice_metrics(df_oof[m_base], "DNA_PROXIMITY", "Direct Base Contact (<= 3.5 A)"))
    records.append(slice_metrics(df_oof[m_phos], "DNA_PROXIMITY", "Phosphate Contact (<= 3.5 A)"))
    records.append(slice_metrics(df_oof[m_indirect], "DNA_PROXIMITY", "Indirect DNA Contact (3.5 - 6.0 A)"))
    records.append(slice_metrics(df_oof[m_distal], "DNA_PROXIMITY", "Distal Non-Interface (> 6.0 A)"))
    
    # 2. Burial Tiers
    burial = df_oof["ctx_burial_frac"].values
    m_buried = (burial >= 0.70)
    m_part = (burial >= 0.30) & (burial < 0.70)
    m_exp = (burial < 0.30)
    
    records.append(slice_metrics(df_oof[m_buried], "BURIAL", "Buried Core (>= 70%)"))
    records.append(slice_metrics(df_oof[m_part], "BURIAL", "Partially Buried (30% - 70%)"))
    records.append(slice_metrics(df_oof[m_exp], "BURIAL", "Solvent Exposed (< 30%)"))
    
    # 3. Water-Mediated Interface Bridge
    w_bridges = df_oof["ctx_water_dna_bridges"].values
    m_w_bridge = (w_bridges > 0)
    m_dry = (w_bridges == 0)
    
    records.append(slice_metrics(df_oof[m_w_bridge], "HYDRATION", "Water-Mediated Interface Bridge"))
    records.append(slice_metrics(df_oof[m_dry], "HYDRATION", "Dry Direct Interface"))
    
    # 4. Electrostatic Alteration
    d_chg = np.abs(df_oof["trans_delta_charge"].values)
    m_chg_alt = (d_chg >= 1.0)
    m_chg_neu = (d_chg == 0.0)
    
    records.append(slice_metrics(df_oof[m_chg_alt], "ELECTROSTATICS", "Charge-Altering (|dQ| >= 1)"))
    records.append(slice_metrics(df_oof[m_chg_neu], "ELECTROSTATICS", "Charge-Neutral (dQ == 0)"))
    
    clean_records = [r for r in records if r is not None]
    df_strat = pd.DataFrame(clean_records)
    
    print("\n[BIOLOGICAL STRATIFICATION RESULTS SUMMARY]")
    for _, r in df_strat.iterrows():
        print(f"  {r['subset_name']:36s} | N={r['n_mutations']:4d} | Delta SSE: {r['delta_sse']:+7.4f} | W/L: {r['complex_wins']:3d}/{r['complex_losses']:3d}")
        
    out_csv = "results/stage97/STAGE97_BIOLOGICAL_STRATIFICATION.csv"
    df_strat.to_csv(out_csv, index=False)
    print(f"\nBiological stratification saved to: {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
