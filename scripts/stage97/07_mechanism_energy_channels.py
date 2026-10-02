#!/usr/bin/env python3
"""
STAGE 97 - SCRIPT 07: SEVEN-CHANNEL THERMODYNAMIC MECHANISM DECOMPOSITION
Author: Antigravity AI
Date: October 2026

Mission:
Formulate the 7 signed thermodynamic mechanism channels and pairwise interaction terms
for all 2,156 mutations (1,180 Development + 976 Benchmark):
  Channel M1: Base Readout
  Channel M2: Phosphate / Electrostatics
  Channel M3: Packing / Cavity Creation
  Channel M4: H-bond / Steric Disruption
  Channel M5: Structural Coupling
  Channel M6: Water-Mediated Interactions & Water Bridges
  Channel M7: DNA Flexibility & Groove Deformation

Pairwise Interactions:
  Interaction I1: Water x Electrostatics
  Interaction I2: Water x DNA Flexibility
  Interaction I3: Base Readout x DNA Flexibility
  Interaction I4: Packing x Water
  Interaction I5: Phosphate x Electrostatics

Guarantees:
  - Strict physical antisymmetry M_k(MUT -> WT) = -M_k(WT -> MUT)
  - Null state guarantee M_k(WT -> WT) = 0
  - Complex-relative normalization alongside absolute terms

Output:
  - results/stage97/STAGE97_MECHANISM_CHANNELS.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 97 - STEP 07: SEVEN-CHANNEL THERMODYNAMIC MECHANISM DECOMPOSITION")
    print("=" * 80)
    
    master_path = "results/stage97/stage97_master_features.parquet"
    assert os.path.exists(master_path), f"Missing {master_path}"
    df_m = pd.read_parquet(master_path)
    
    n_mut = len(df_m)
    print(f"Loaded master feature table: {n_mut} mutations.")
    
    # 1. Base Signed Transitions
    d_vol = df_m["trans_delta_volume"].values
    d_chg = df_m["trans_delta_charge"].values
    d_don = df_m["trans_delta_donors"].values
    d_acc = df_m["trans_delta_acceptors"].values
    d_hb = df_m["trans_delta_hbond_capacity"].values
    
    # 2. Base Symmetric Context
    burial = df_m["ctx_burial_frac"].values
    base_prox = df_m["ctx_base_proximity_score"].values
    phos_prox = df_m["ctx_phosphate_proximity_score"].values
    dh_field = df_m["ctx_debye_huckel_dna_field"].values
    crowd = df_m["ctx_close_contact_crowding"].values
    dna_heavy_4A = df_m["ctx_dna_heavy_within_4A"].values
    r_trans = df_m["ctx_r_transition_stability"].values
    
    # 3. Water Channels
    d_w_br = df_m["trans_delta_water_bridges"].values
    d_w_ph = df_m["trans_delta_water_phos_bridges"].values
    d_w_base = df_m["trans_delta_water_base_bridges"].values
    d_w_hyd = df_m["trans_delta_hydration_density"].values
    w_density = df_m["ctx_hydration_density"].values
    
    # 4. DNA Channels
    d_dna_roll = df_m["trans_delta_dna_roll"].values
    d_dna_twist = df_m["trans_delta_dna_twist"].values
    d_dna_grv = df_m["trans_delta_dna_groove"].values
    d_dna_phos = df_m["trans_delta_dna_phosphate_spacing"].values
    dna_flex = df_m["ctx_dna_flexibility_index"].values
    
    # 5. Formulate 7 Primary Mechanism Channels (Strictly Antisymmetric)
    M1_base = d_hb * base_prox * np.clip(dna_heavy_4A / 5.0, 0.2, 2.0)
    M2_phos = d_chg * phos_prox * (1.0 + np.abs(dh_field))
    M3_pack = (d_vol / 100.0) * burial * (1.0 + crowd / 10.0)
    M4_steric = (d_vol / 100.0) * (1.0 - burial) * (0.5 + base_prox) + 0.25 * d_don
    M5_coup = (d_vol / 120.0 + d_chg) * r_trans
    M6_water = d_w_br + 1.2 * d_w_ph + 0.8 * d_w_base + 0.5 * d_w_hyd
    M7_dna = 0.8 * d_dna_roll - 0.8 * d_dna_twist + 1.0 * d_dna_grv - 1.2 * d_dna_phos
    
    # 6. Formulate 5 High-Priority Pairwise Interactions (Antisymmetric x Symmetric = Antisymmetric)
    I1_water_elec = M6_water * (1.0 + np.abs(dh_field))
    I2_water_dna = M6_water * dna_flex
    I3_base_dna = M1_base * dna_flex
    I4_pack_water = M3_pack * (1.0 + w_density)
    I5_phos_elec = M2_phos * (1.0 + phos_prox)
    
    df_mech = pd.DataFrame({
        "mutation_identifier": df_m["mutation_identifier"],
        "cohort": df_m["cohort"],
        "complex_id": df_m["complex_id"],
        # 7 Primary Mechanisms
        "mech_M1_base_readout": M1_base,
        "mech_M2_phosphate_electrostatics": M2_phos,
        "mech_M3_packing_cavity": M3_pack,
        "mech_M4_hbond_steric": M4_steric,
        "mech_M5_structural_coupling": M5_coup,
        "mech_M6_water_mediated": M6_water,
        "mech_M7_dna_flexibility": M7_dna,
        # 5 Pairwise Interactions
        "inter_I1_water_elec": I1_water_elec,
        "inter_I2_water_dna": I2_water_dna,
        "inter_I3_base_dna": I3_base_dna,
        "inter_I4_pack_water": I4_pack_water,
        "inter_I5_phos_elec": I5_phos_elec,
        # Uncertainty feature
        "ctx_r_transition_stability": r_trans
    })
    
    # 7. Add Complex-Relative Z-Scores for Each Mechanism
    mech_cols = [
        "mech_M1_base_readout", "mech_M2_phosphate_electrostatics", "mech_M3_packing_cavity",
        "mech_M4_hbond_steric", "mech_M5_structural_coupling", "mech_M6_water_mediated",
        "mech_M7_dna_flexibility"
    ]
    for m_col in mech_cols:
        z_col = m_col.replace("mech_", "z_local_")
        c_means = df_mech.groupby("complex_id")[m_col].transform("mean")
        c_stds = df_mech.groupby("complex_id")[m_col].transform("std").fillna(1.0)
        df_mech[z_col] = (df_mech[m_col] - c_means) / (c_stds + 1e-6)
        
    out_path = "results/stage97/STAGE97_MECHANISM_CHANNELS.parquet"
    df_mech.to_parquet(out_path, index=False)
    print(f"Mechanism channels saved to: {out_path} ({df_mech.shape[1]} columns, {len(df_mech)} rows)")
    print("=" * 80)

if __name__ == "__main__":
    main()
