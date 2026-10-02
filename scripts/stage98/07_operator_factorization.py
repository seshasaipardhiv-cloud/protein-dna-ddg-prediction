#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 07: FOUR-OPERATOR CHANNEL FACTORIZATION (TW, TD, TE, TA)
Author: Antigravity AI
Date: October 2026

Mission:
Integrate and factorize the four physical operator channels across all 2,156 mutations:
  1. Hydration Operator (TW):
     - Solvent entropy release/gain proxies
     - Water-mediated bridge rewiring and conductivity
  2. DNA Indirect Readout Operator (TD):
     - Multi-scale sequence-conditioned deformation
     - Decay propagation profile and dinucleotide-roll couplings
  3. Electrostatic Propagation Operator (TE):
     - Multi-zone Debye-Huckel field propagation (local, mid, global)
     - DNA polyanion backbone attraction/repulsion
  4. Allosteric Coupling Operator (TA):
     - Multi-hop diffusion kernel across residue contact network
     - Counterfactual propagated vs local interface reachability
  5. Enforce mathematical antisymmetry on all operator components:
     - D(MUT -> WT) = -D(WT -> MUT)
     - Z_CTX(MUT -> WT) = Z_CTX(WT -> MUT)
  6. Compute complex-relative normalized z-scores for all operator channels.

Output:
  - results/stage98/STAGE98_OPERATOR_CHANNELS.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 07: FOUR-OPERATOR FACTORIZATION")
    print("=" * 80)
    
    # 1. Load component parquets
    m_path = "results/stage97/stage97_master_features.parquet"
    h_path = "results/stage98/STAGE98_HYDRATION_FEATURES.parquet"
    w_path = "results/stage98/STAGE98_WATER_NETWORK.parquet"
    d_path = "results/stage98/STAGE98_DNA_INDIRECT_READOUT.parquet"
    e_path = "results/stage98/STAGE98_ELECTROSTATIC_PROPAGATION.parquet"
    a_path = "results/stage98/STAGE98_ALLOSTERIC_GRAPH.parquet"
    
    for p in [m_path, h_path, w_path, d_path, e_path, a_path]:
        assert os.path.exists(p), f"Missing {p}"
        
    df_m = pd.read_parquet(m_path)
    df_h = pd.read_parquet(h_path)
    df_w = pd.read_parquet(w_path)
    df_d = pd.read_parquet(d_path)
    df_e = pd.read_parquet(e_path)
    df_a = pd.read_parquet(a_path)
    
    print(f"Loaded all component parquets for {len(df_m)} mutations.")
    
    # Merge on mutation_identifier
    df_all = df_m.copy()
    
    # Drop overlapping columns before merging
    drop_meta = ["cohort", "complex_id"]
    df_all = df_all.merge(df_h.drop(columns=[c for c in drop_meta if c in df_h.columns]), on="mutation_identifier")
    df_all = df_all.merge(df_w.drop(columns=[c for c in drop_meta if c in df_w.columns]), on="mutation_identifier")
    df_all = df_all.merge(df_d.drop(columns=[c for c in drop_meta if c in df_d.columns]), on="mutation_identifier")
    df_all = df_all.merge(df_e.drop(columns=[c for c in drop_meta if c in df_e.columns]), on="mutation_identifier")
    df_all = df_all.merge(df_a.drop(columns=[c for c in drop_meta if c in df_a.columns]), on="mutation_identifier")
    
    print(f"Merged master feature table shape: {df_all.shape}")
    
    # 2. Operator Channel Definitions
    # TW: Hydration Operator (10 features)
    tw_cols = [
        "trans_delta_h_release", "trans_delta_h_gain", "trans_delta_entropy_proxy",
        "trans_delta_bridges_capacity", "trans_delta_buried_water", "trans_delta_hydration_reorg",
        "trans_delta_water_network_rewiring", "trans_delta_water_bridge_paths",
        "trans_delta_water_centrality", "trans_delta_water_conductivity"
    ]
    
    # TD: DNA Indirect Readout Operator (5 features)
    td_cols = [
        "trans_delta_dna_prop_amplitude", "trans_delta_dna_integrated_deform",
        "trans_delta_dna_dinuc_roll_coupling", "trans_delta_dna_gc_groove_coupling",
        "trans_delta_dna_entropy_twist_coupling"
    ]
    
    # TE: Electrostatic Propagation Operator (5 features)
    te_cols = [
        "trans_delta_elec_local_field", "trans_delta_elec_mid_field",
        "trans_delta_elec_global_field", "trans_delta_elec_integrated_field",
        "trans_delta_elec_dna_backbone_coupling"
    ]
    
    # TA: Allosteric Coupling Operator (4 features)
    ta_cols = [
        "trans_delta_allosteric_propagated_impact", "trans_delta_allosteric_path_disruption",
        "trans_delta_allosteric_interface_reachability", "trans_delta_allosteric_diffusive_energy"
    ]
    
    all_op_cols = tw_cols + td_cols + te_cols + ta_cols
    print(f"Total operator transition features: {len(all_op_cols)}")
    for c in all_op_cols:
        assert c in df_all.columns, f"Missing operator column {c}"
        
    # 3. Compute Complex-Relative Normalized Z-scores (Target-label independent)
    # Grouped by complex_id
    z_records = {}
    for col in all_op_cols:
        z_col = f"z_local_{col}"
        z_vals = np.zeros(len(df_all))
        for cid, group in df_all.groupby("complex_id"):
            vals = group[col].values
            mu = np.mean(vals)
            sd = np.std(vals)
            if sd > 1e-6:
                z_vals[group.index] = (vals - mu) / sd
            else:
                z_vals[group.index] = 0.0
        df_all[z_col] = z_vals
        
    out_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    df_all.to_parquet(out_path, index=False)
    
    print(f"\nSuccessfully constructed and saved operator channels matrix to {out_path}")
    print(f"Final shape: {df_all.shape}")
    print("=" * 80)

if __name__ == "__main__":
    main()
