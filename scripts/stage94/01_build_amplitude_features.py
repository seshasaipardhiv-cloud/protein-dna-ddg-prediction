"""
Stage 94 - Script 01: Build Amplitude Features & Interaction Bank
Author: Antigravity AI
Date: October 2026

Mission:
Build a rich mechanism-strength and interaction feature bank starting from
results/stage93/STAGE93_MECHANISM_TABLE.parquet.

Includes:
A. Direct base-readout features
B. Phosphate/electrostatic features
C. Packing/cavity features
D. Structural coupling features
E. Steric mechanisms
F. Physical interaction terms:
   - charge_change * DNA_proximity
   - charge_change * phosphate_density
   - buried_volume_loss * burial_fraction
   - volume_loss * packing_density
   - base_contact_loss * base_proximity
   - hbond_loss * DNA_proximity
   - network_degree_change * packing_disruption
"""

import os
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 01: BUILD AMPLITUDE FEATURES & INTERACTION BANK")
    print("=" * 80)
    
    in_path = "results/stage93/STAGE93_MECHANISM_TABLE.parquet"
    assert os.path.exists(in_path), f"Missing {in_path}"
    df = pd.read_parquet(in_path)
    print(f"Loaded Stage 93 table: {df.shape}")
    
    # Base Proximities (smooth, dimensionless [0, 1])
    min_b = np.clip(df["min_base_dist"].values, 0.0, 50.0)
    min_p = np.clip(df["min_phosphate_dist"].values, 0.0, 50.0)
    min_dna = np.minimum(min_b, min_p)
    
    df["base_proximity_score"] = 1.0 / (1.0 + min_b / 3.5)
    df["phosphate_proximity_score"] = 1.0 / (1.0 + min_p / 3.5)
    df["dna_proximity_score"] = 1.0 / (1.0 + min_dna / 3.5)
    
    # Base contact features
    tot_base_contacts = df["contact_count_A"] + df["contact_count_T"] + df["contact_count_G"] + df["contact_count_C"]
    df["total_base_contacts"] = tot_base_contacts
    df["base_contact_density"] = tot_base_contacts / (df["dna_heavy_within_5A"] + 1.0)
    
    # Base contact loss proxy
    df["base_contact_loss_proxy"] = df["base_hbond_loss_proxy"] + (df["is_direct_base_contact"] * (df["delta_volume"] < -20.0).astype(float))
    
    # Phosphate & Electrostatic Features
    df["elec_phosphate_interaction"] = df["delta_charge"] * df["phosphate_proximity_score"]
    df["charge_x_dna_proximity"] = df["delta_charge"] * df["dna_proximity_score"]
    df["charge_x_phosphate_density"] = df["delta_charge"] * (df["n_phosphates_within_6A"] / 5.0)
    df["charge_polar_coupling"] = (df["local_prot_pos_score"] - df["local_prot_neg_score"]) * df["delta_charge"]
    
    # Packing & Cavity Interaction Features
    df["volume_loss_x_burial_sq"] = df["buried_volume_loss"] * (df["burial_frac"] ** 2)
    df["volume_loss_x_packing"] = df["buried_volume_loss"] * df["close_contact_crowding"]
    df["cavity_destabilization_proxy"] = np.maximum(0.0, -df["delta_volume"]) * df["burial_frac"] / (1.0 + df["wt_sasa"] / 100.0)
    df["packing_deficit_ratio"] = df["buried_volume_loss"] / (1.0 + df["mut_sasa"] / 50.0)
    
    # Structural Coupling & H-bond loss interactions
    tot_hb_loss = df["net_donor_loss"] + df["net_acceptor_loss"]
    df["total_hbond_loss"] = tot_hb_loss
    df["hbond_loss_x_dna_prox"] = tot_hb_loss * df["dna_proximity_score"]
    df["base_contact_loss_x_base_prox"] = df["base_contact_loss_proxy"] * df["base_proximity_score"]
    
    df["struct_coupling_x_packing"] = df["structural_coupling_score"] * df["close_contact_crowding"]
    df["network_degree_change_proxy"] = (df["abs_delta_volume"] / 30.0) + np.abs(df["delta_charge"])
    df["network_degree_x_packing_disruption"] = df["network_degree_change_proxy"] * df["structural_coupling_score"]
    
    # Steric Interaction Features
    df["bulk_increase_proxy"] = np.maximum(0.0, df["delta_volume"]) * df["close_contact_crowding"]
    df["dna_facing_bulk_clash"] = df["bulk_increase_facing_dna"] * df["dna_proximity_score"]
    
    # Stage 76 prior confidence proxy (from burial and distance)
    # Stage 76 is most confident at exposed, non-interface mutations
    df["s76_prior_stability"] = (1.0 - df["burial_frac"]) * (1.0 - df["dna_proximity_score"])
    
    out_path = "results/stage94/stage94_raw_features.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved expanded feature bank: {df.shape} -> {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
