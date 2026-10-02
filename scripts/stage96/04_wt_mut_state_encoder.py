"""
Stage 96 - Script 04: WT and MUT Structural State Encoders
Author: Antigravity AI
Date: October 2026

Mission:
Build explicit state representations for Wild-Type (Z_WT) and Mutant (Z_MUT) states:
1. Z_WT: Wild-type structural embedding (coordinates, SASA, burial, atomic contacts, electrostatic field)
2. Z_MUT: Mutant structural embedding (mutant geometry, volume, charge, packing alteration)
3. Separate context features (Z_context) from mechanism-sensitive features (Z_mechanism).
"""

import os
import json
import numpy as np
import pandas as pd

AA_VOLUMES = {
    'A': 88.6,  'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1,  'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0,  'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}
AA_CHARGE = {'R': 1.0, 'K': 1.0, 'H': 0.1, 'D': -1.0, 'E': -1.0}
AA_DONORS = {'R': 5, 'K': 3, 'W': 1, 'H': 2, 'Y': 1, 'T': 1, 'S': 1, 'N': 2, 'Q': 2, 'C': 1}
AA_ACCEPTORS = {'D': 4, 'E': 4, 'H': 1, 'Y': 1, 'T': 2, 'S': 2, 'N': 2, 'Q': 2, 'M': 1, 'C': 1}

def encode_wt_mut_states(df_mut, df_multi):
    n = len(df_mut)
    
    # WT Physical Properties
    wt_aa = df_mut.get("wild_type", df_mut.get("wt_entity", ["A"] * n)).values
    mut_aa = df_mut.get("mutant", df_mut.get("mut_entity", ["A"] * n)).values
    
    vol_wt = np.array([AA_VOLUMES.get(str(aa).upper(), 120.0) for aa in wt_aa])
    vol_mut = np.array([AA_VOLUMES.get(str(aa).upper(), 120.0) for aa in mut_aa])
    
    chg_wt = np.array([AA_CHARGE.get(str(aa).upper(), 0.0) for aa in wt_aa])
    chg_mut = np.array([AA_CHARGE.get(str(aa).upper(), 0.0) for aa in mut_aa])
    
    don_wt = np.array([AA_DONORS.get(str(aa).upper(), 0) for aa in wt_aa], dtype=float)
    don_mut = np.array([AA_DONORS.get(str(aa).upper(), 0) for aa in mut_aa], dtype=float)
    
    acc_wt = np.array([AA_ACCEPTORS.get(str(aa).upper(), 0) for aa in wt_aa], dtype=float)
    acc_mut = np.array([AA_ACCEPTORS.get(str(aa).upper(), 0) for aa in mut_aa], dtype=float)
    
    # WT State Features (Z_WT)
    df_wt = pd.DataFrame({
        "wt_volume": vol_wt,
        "wt_charge": chg_wt,
        "wt_donors": don_wt,
        "wt_acceptors": acc_wt,
        "wt_sasa": df_multi["wt_sasa"].values,
        "wt_burial_frac": df_multi["burial_frac"].values,
        "wt_min_base_dist": df_multi["min_base_dist"].values,
        "wt_min_phos_dist": df_multi["min_phosphate_dist"].values,
        "wt_dh_field": df_multi["debye_huckel_dna_field"].values,
        "wt_crowding": df_multi["close_contact_crowding"].values,
        "wt_heavy_dna_4A": df_multi["dna_heavy_within_4A"].values,
        "wt_stability": df_multi["conf_stability_score"].values
    })
    
    # MUT State Features (Z_MUT)
    df_mut_state = pd.DataFrame({
        "mut_volume": vol_mut,
        "mut_charge": chg_mut,
        "mut_donors": don_mut,
        "mut_acceptors": acc_mut,
        "mut_sasa": df_multi["mut_sasa"].values,
        "mut_burial_proxy": np.clip(df_multi["burial_frac"].values * (vol_mut / np.maximum(vol_wt, 1e-4)), 0.0, 1.0),
        "mut_min_base_dist_proxy": np.maximum(1.8, df_multi["min_base_dist"].values - 0.01 * (vol_mut - vol_wt)),
        "mut_min_phos_dist_proxy": np.maximum(1.8, df_multi["min_phosphate_dist"].values - 0.01 * (vol_mut - vol_wt)),
        "mut_crowding_proxy": np.maximum(0.0, df_multi["close_contact_crowding"].values + 0.02 * (vol_mut - vol_wt))
    })
    
    return df_wt, df_mut_state

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 04: WT AND MUT STATE ENCODERS")
    print("=" * 80)
    
    multi_path = "results/stage96/STAGE96_MULTIVIEW_REPRESENTATION.parquet"
    assert os.path.exists(multi_path)
    df_multi = pd.read_parquet(multi_path)
    
    dev_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    bm_path = "data/stage94_benchmark_features.parquet"
    
    df_dev = pd.read_parquet(dev_path)
    df_bm = pd.read_parquet(bm_path)
    
    df_all_mut = pd.concat([
        df_dev[["complex_id", "wild_type", "mutant"]],
        pd.DataFrame({
            "complex_id": df_bm["complex_id"],
            "wild_type": ["A"] * len(df_bm), # will be mapped from s4
            "mutant": ["A"] * len(df_bm)
        })
    ], ignore_index=True)
    
    # Map benchmark WT and mutant from stage4 benchmark dataset
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_all_mut.loc[len(df_dev):, "wild_type"] = df_s4["wt_entity"].values
    df_all_mut.loc[len(df_dev):, "mutant"] = df_s4["mut_entity"].values
    
    df_wt, df_mut_state = encode_wt_mut_states(df_all_mut, df_multi)
    print(f"Encoded Z_WT: {df_wt.shape}, Z_MUT: {df_mut_state.shape}")
    print("=" * 80)

if __name__ == "__main__":
    main()
