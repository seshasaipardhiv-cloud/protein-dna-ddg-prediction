"""
Stage 96 - Script 05: Explicit State Transition Representation (Delta Z)
Author: Antigravity AI
Date: October 2026

Mission:
Construct the explicit state transition representation for all 2,156 mutations:
1. Compute Delta Z = Z_MUT - Z_WT (physical, geometric, and electrostatics state transitions).
2. Formulate Z_pair = [Z_WT, Z_MUT, Delta Z, Z_context, Z_conformer].
3. Disentangle Z_mechanism (mutation-level biophysics) from Z_context (complex environment).
4. Output: results/stage96/STAGE96_TRANSITION_REPRESENTATION.parquet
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
    df_wt = pd.DataFrame({
        "wt_volume": vol_wt, "wt_charge": chg_wt, "wt_donors": don_wt, "wt_acceptors": acc_wt,
        "wt_sasa": df_multi["wt_sasa"].values, "wt_burial_frac": df_multi["burial_frac"].values,
        "wt_min_base_dist": df_multi["min_base_dist"].values, "wt_min_phos_dist": df_multi["min_phosphate_dist"].values,
        "wt_dh_field": df_multi["debye_huckel_dna_field"].values, "wt_crowding": df_multi["close_contact_crowding"].values,
        "wt_heavy_dna_4A": df_multi["dna_heavy_within_4A"].values, "wt_stability": df_multi["conf_stability_score"].values
    })
    df_mut_state = pd.DataFrame({
        "mut_volume": vol_mut, "mut_charge": chg_mut, "mut_donors": don_mut, "mut_acceptors": acc_mut,
        "mut_sasa": df_multi["mut_sasa"].values,
        "mut_burial_proxy": np.clip(df_multi["burial_frac"].values * (vol_mut / np.maximum(vol_wt, 1e-4)), 0.0, 1.0),
        "mut_min_base_dist_proxy": np.maximum(1.8, df_multi["min_base_dist"].values - 0.01 * (vol_mut - vol_wt)),
        "mut_min_phos_dist_proxy": np.maximum(1.8, df_multi["min_phosphate_dist"].values - 0.01 * (vol_mut - vol_wt)),
        "mut_crowding_proxy": np.maximum(0.0, df_multi["close_contact_crowding"].values + 0.02 * (vol_mut - vol_wt))
    })
    return df_wt, df_mut_state

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 05: EXPLICIT STATE TRANSITION REPRESENTATION (DELTA Z)")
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
            "wild_type": ["A"] * len(df_bm),
            "mutant": ["A"] * len(df_bm)
        })
    ], ignore_index=True)
    
    df_s4 = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_all_mut.loc[len(df_dev):, "wild_type"] = df_s4["wt_entity"].values
    df_all_mut.loc[len(df_dev):, "mutant"] = df_s4["mut_entity"].values
    
    df_wt, df_mut_state = encode_wt_mut_states(df_all_mut, df_multi)
    
    # 1. Delta Z Computation
    df_delta = pd.DataFrame({
        "delta_volume": df_mut_state["mut_volume"] - df_wt["wt_volume"],
        "abs_delta_volume": np.abs(df_mut_state["mut_volume"] - df_wt["wt_volume"]),
        "delta_charge": df_mut_state["mut_charge"] - df_wt["wt_charge"],
        "abs_delta_charge": np.abs(df_mut_state["mut_charge"] - df_wt["wt_charge"]),
        "is_charge_flip": ((df_wt["wt_charge"] * df_mut_state["mut_charge"]) < 0).astype(float),
        "delta_donors": df_mut_state["mut_donors"] - df_wt["wt_donors"],
        "delta_acceptors": df_mut_state["mut_acceptors"] - df_wt["wt_acceptors"],
        "delta_sasa": df_mut_state["mut_sasa"] - df_wt["wt_sasa"],
        "delta_burial": df_mut_state["mut_burial_proxy"] - df_wt["wt_burial_frac"],
        "delta_base_dist": df_mut_state["mut_min_base_dist_proxy"] - df_wt["wt_min_base_dist"],
        "delta_phos_dist": df_mut_state["mut_min_phos_dist_proxy"] - df_wt["wt_min_phos_dist"],
        "delta_crowding": df_mut_state["mut_crowding_proxy"] - df_wt["wt_crowding"]
    })
    
    # Prefix columns
    df_wt_pref = df_wt.add_prefix("z_wt_")
    df_mut_pref = df_mut_state.add_prefix("z_mut_")
    df_delta_pref = df_delta.add_prefix("z_delta_")
    
    # Extract Context and Conformer views from df_multi
    context_cols = [
        "cohort", "complex_id", "wt_sasa", "burial_frac", "close_contact_crowding",
        "base_proximity_score", "phosphate_proximity_score", "dna_proximity_score",
        "debye_huckel_dna_field", "conf_stability_score", "conf_mean_base_dist",
        "conf_std_base_dist", "conf_mean_phos_dist", "conf_std_phos_dist",
        "conf_contact_preservation_ratio"
    ]
    df_context_sub = df_multi[context_cols].copy()
    
    # Combine full transition representation
    df_trans = pd.concat([df_context_sub, df_wt_pref, df_mut_pref, df_delta_pref], axis=1)
    
    out_parquet = "results/stage96/STAGE96_TRANSITION_REPRESENTATION.parquet"
    df_trans.to_parquet(out_parquet, index=False)
    
    print(f"Constructed Transition Representation: {df_trans.shape}")
    print(f"  Z_WT features: {df_wt.shape[1]}")
    print(f"  Z_MUT features: {df_mut_state.shape[1]}")
    print(f"  Delta Z features: {df_delta.shape[1]}")
    print(f"  Context & Conformer features: {len(context_cols) - 2}")
    print(f"Saved -> {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
