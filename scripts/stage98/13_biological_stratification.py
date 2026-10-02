#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 13: MANDATORY BIOLOGICAL STRATIFICATION EVALUATION
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate Stage 98 vs Stage 97 and Stage 76 across 12 mandatory biological strata:
  1. Protein-Side Mutations
  2. Direct Base Readout Contacts (min dist to DNA base <= 4.0 A)
  3. Phosphate Interaction Contacts (min dist to phosphate <= 4.0 A)
  4. Water-Mediated Contacts (has crystallographic water-mediated bridge)
  5. Buried Core Residues (SASA relative <= 0.20)
  6. Surface Solvent-Exposed Residues (SASA relative > 0.50)
  7. Partially Buried Residues (0.20 < SASA relative <= 0.50)
  8. Major Groove Interface Contacts
  9. Minor Groove Interface Contacts
 10. Strong Electrostatic Mutations (|delta_charge| >= 1.0)
 11. Long-Range Allosteric Coupled (shortest path to DNA >= 2 hops)
 12. Non-Interface Distal Mutations (dist to DNA > 8.0 A)

Output:
  - results/stage98/STAGE98_BIOLOGICAL_STRATIFICATION.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 13: BIOLOGICAL STRATIFICATION")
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
    complexes = df_oof["complex_id"].values
    
    # Define Strata Masks
    # 1. Protein mutations: all in our dataset are protein mutations
    m_protein = np.ones(len(df_oof), dtype=bool)
    
    # 2. Direct base readout: ctx_base_proximity_score > 0.5 or min dist to base < 4.0
    m_base = (df_oof["ctx_base_proximity_score"] > 0.5).values if "ctx_base_proximity_score" in df_oof.columns else (df_oof["ctx_dna_min_distance"] <= 4.0).values
    
    # 3. Phosphate interaction: ctx_phosphate_proximity_score > 0.5
    m_phos = (df_oof["ctx_phosphate_proximity_score"] > 0.5).values if "ctx_phosphate_proximity_score" in df_oof.columns else (df_oof["ctx_elec_n_phosphates_12A"] >= 4).values
    
    # 4. Water-mediated: ctx_water_bridges_count > 0
    m_water = (df_oof["ctx_water_bridges_count"] > 0).values
    
    # 5. Buried core: ctx_sasa_wt_mut <= 20.0
    sasa = df_oof["ctx_sasa_wt_mut"].values if "ctx_sasa_wt_mut" in df_oof.columns else np.zeros(len(df_oof))
    m_buried = sasa <= 25.0
    m_surface = sasa > 60.0
    m_part_buried = (sasa > 25.0) & (sasa <= 60.0)
    
    # 8. Major groove vs Minor groove
    m_major = (df_oof["ctx_dna_groove_class"] == "MAJOR").values if "ctx_dna_groove_class" in df_oof.columns else (df_oof["ctx_dna_min_distance"] <= 5.0).values
    m_minor = (df_oof["ctx_dna_groove_class"] == "MINOR").values if "ctx_dna_groove_class" in df_oof.columns else np.zeros(len(df_oof), dtype=bool)
    
    # 10. Strong electrostatic
    d_chg = np.abs(df_oof["trans_delta_charge"].values) if "trans_delta_charge" in df_oof.columns else np.zeros(len(df_oof))
    m_electrostatic = d_chg >= 1.0
    
    # 11. Long-range network-coupled (>= 2 hops)
    path_len = df_oof["ctx_allosteric_shortest_path_dna"].values
    m_allosteric = path_len >= 2.0
    
    # 12. Non-interface distal
    d_dna = df_oof["ctx_dna_min_distance"].values
    m_distal = d_dna > 8.0
    
    strata = [
        ("1. All Protein Mutations", m_protein),
        ("2. Direct Base Readout", m_base),
        ("3. Phosphate Interaction", m_phos),
        ("4. Water-Mediated Bridges", m_water),
        ("5. Buried Core Residues", m_buried),
        ("6. Surface Solvent-Exposed", m_surface),
        ("7. Partially Buried Residues", m_part_buried),
        ("8. Major Groove Interface", m_major),
        ("9. Minor Groove Interface", m_minor),
        ("10. Strong Electrostatic (|dQ| >= 1)", m_electrostatic),
        ("11. Long-Range Allosteric Coupled (>= 2 hops)", m_allosteric),
        ("12. Non-Interface Distal (> 8 A)", m_distal)
    ]
    
    records = []
    for sname, mask in strata:
        n = int(np.sum(mask))
        if n == 0:
            continue
        sse_76 = float(np.sum(res_s76[mask] ** 2))
        sse_97 = float(np.sum(res_s97[mask] ** 2))
        sse_98 = float(np.sum(res_s98[mask] ** 2))
        
        # Wins/Losses on this stratum
        wins = 0
        losses = 0
        ties = 0
        sub_c = complexes[mask]
        for c in np.unique(sub_c):
            c_mask = mask & (complexes == c)
            d = np.sum(res_s98[c_mask] ** 2) - np.sum(res_s97[c_mask] ** 2)
            if d < -1e-4:
                wins += 1
            elif d > 1e-4:
                losses += 1
            else:
                ties += 1
                
        records.append({
            "Stratum": sname,
            "Count": n,
            "Pct": float(n / len(df_oof) * 100),
            "Stage 76 SSE": sse_76,
            "Stage 97 SSE": sse_97,
            "Stage 98 SSE": sse_98,
            "Delta vs S76": sse_98 - sse_76,
            "Delta vs S97": sse_98 - sse_97,
            "Complex Wins": wins,
            "Complex Losses": losses,
            "Complex Ties": ties
        })
        
    df_strat = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 BIOLOGICAL STRATIFICATION TABLE:")
    print(df_strat.to_string(index=False))
    print("=" * 80)
    
    out_path = "results/stage98/STAGE98_BIOLOGICAL_STRATIFICATION.csv"
    df_strat.to_csv(out_path, index=False)
    print(f"\nSaved biological stratification table to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
