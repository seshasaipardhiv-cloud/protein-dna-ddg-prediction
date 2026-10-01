"""
Stage 75 - Script 03: Mutation Mechanism Feature Extraction & Representation
Constructs standardized mechanism representations across four physical axes:
  1. Chemical state deltas (charge, volume, hydropathy, polarity, aromaticity, donors/acceptors)
  2. Structural state deltas (contacts, contact density, H-bond loss/gain, SASA, burial)
  3. Energy state deltas (vdW, electrostatics, total energy, contact potentials)
  4. Partner context (DNA proximity, contact density, interface orientation)
Outputs:
  results/stage75/STAGE75_MECHANISM_FEATURES.csv
  results/stage75/stage75_mech_feat_dev.parquet
  results/stage75/stage75_mech_feat_bench.parquet
"""
import json
import os
import numpy as np
import pandas as pd

CORE_MECH_COLS = [
    # Chemical
    'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_polarity',
    'delta_aromatic', 'delta_mw', 'delta_donors', 'delta_acceptors',
    # Structural
    'contact_density', 'total_contacts', 'polar_contacts', 'nonpolar_contacts',
    'delta_interface_contacts', 'contacts_CN', 'contacts_NN', 'contacts_NO',
    'contacts_CC', 'contacts_CP', 'hb_total', 'hb_lost', 'hb_gained',
    'is_hb_disrupted', 'delta_hb_sidechain', 'mut_sasa', 'wt_sasa',
    'delta_sasa', 'delta_asa_binding',
    # Energy
    'delta_vdw_energy', 'delta_elec_energy', 'total_delta_energy', 'blosum62_score',
    'e_contact_potential', 'delta_cf_helix', 'delta_cf_sheet',
    # Partner Context
    'min_dna_distance', 'is_distal', 'is_direct_contact'
]

def engineer_mechanism_features(df):
    X_base = df[CORE_MECH_COLS].copy()
    
    # Derived physical mechanism couplings
    X_base['charge_density_ratio'] = X_base['delta_charge'] / (X_base['contact_density'] + 0.1)
    X_base['volume_packing_coupling'] = (X_base['delta_volume'] / 50.0) * X_base['contact_density']
    X_base['elec_dna_proximity'] = X_base['delta_elec_energy'] / (X_base['min_dna_distance'] + 1.0)
    X_base['hbond_contact_disruption'] = X_base['is_hb_disrupted'] * (X_base['total_contacts'] / 10.0)
    X_base['sasa_burial_delta'] = X_base['delta_sasa'] * (1.0 - np.clip(X_base['mut_sasa'] / 200.0, 0.0, 1.0))
    X_base['aromatic_packing_coupling'] = X_base['delta_aromatic'] * X_base['contact_density']
    
    return X_base

def main():
    print("=== Stage 75 - Step 03: Mutation Mechanism Feature Extraction ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Development Cohort
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_mech_dev = engineer_mechanism_features(df_dev)
    df_mech_dev['complex_id'] = df_dev['complex_id'].values
    if 'mutation_id' in df_dev.columns:
        df_mech_dev['mutation_id'] = df_dev['mutation_id'].values
    else:
        df_mech_dev['mutation_id'] = [f"dev_{i}" for i in range(len(df_dev))]
    df_mech_dev.to_parquet("results/stage75/stage75_mech_feat_dev.parquet", index=False)
    print(f"  Extracted {df_mech_dev.shape[1] - 2} mechanism features on Development (N={len(df_mech_dev)})")
    
    # 2. Benchmark Cohort (strictly structural/unlabeled)
    df_bench_feat = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv")
    df_mech_bench = engineer_mechanism_features(df_bench_feat)
    df_mech_bench['complex_id'] = df_s73_bench['complex_id'].values
    df_mech_bench['mutation_id'] = df_s73_bench['mutation_id'].values
    df_mech_bench.to_parquet("results/stage75/stage75_mech_feat_bench.parquet", index=False)
    print(f"  Extracted {df_mech_bench.shape[1] - 2} mechanism features on Benchmark (N={len(df_mech_bench)})")
    
    # 3. Save STAGE75_MECHANISM_FEATURES.csv for benchmark inspection
    df_out = df_mech_bench.copy()
    df_out.insert(0, "wild_type", df_s73_bench['wild_type'].values)
    df_out.insert(1, "mutant", df_s73_bench['mutant'].values)
    out_csv = "results/stage75/STAGE75_MECHANISM_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_MECHANISM_FEATURES.csv ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
