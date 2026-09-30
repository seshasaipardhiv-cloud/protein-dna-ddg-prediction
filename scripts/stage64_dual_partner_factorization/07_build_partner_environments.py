"""
Stage 64 - Script 07: Build Partner Environments
Constructs the conditioning partner interface environment for both protein and DNA mutations:
  - Protein mutations: conditioned on local DNA interface environment (contact density, DNA distance,
    phosphate contacts CP/NP/OP, electrostatic & vdw interface energies, SASA burial)
  - DNA mutations: conditioned on local protein interface environment (protein contact counts,
    groove geometry, electrostatic potential, polar/nonpolar interface balance)

Outputs:
  results/stage64/stage64_partner_environments.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def build_protein_partner_env(prot_df):
    """
    Extract DNA-interface environment features for protein mutations.
    """
    cols = [
        'min_dna_distance', 'contact_density', 'total_contacts',
        'contacts_CP', 'contacts_NP', 'contacts_OP',
        'polar_contacts', 'nonpolar_contacts',
        'delta_elec_energy', 'delta_vdw_energy',
        'is_direct_contact', 'is_interface_buried'
    ]
    # Filter available
    avail = [c for c in cols if c in prot_df.columns]
    env_prot = prot_df[avail].fillna(0.0).values.astype(np.float32)
    return env_prot, avail

def build_dna_partner_env(dna_df):
    """
    Extract protein-interface environment features for DNA mutations.
    """
    # From DNA features: first 12 features capture the contact and interface geometry
    feat_cols = [f'dna_feat_{i}' for i in range(12)]
    avail = [c for c in feat_cols if c in dna_df.columns]
    env_dna = dna_df[avail].fillna(0.0).values.astype(np.float32)
    return env_dna, avail

def main():
    print("=== Stage 64 - Step 07: Build Partner Environments ===")

    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    dna_df  = pd.read_parquet("results/stage64/stage64_dna_train.parquet")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

    E_prot_tr, cols_prot = build_protein_partner_env(prot_df)
    E_prot_bench, _      = build_protein_partner_env(bench_pda)
    E_dna_tr, cols_dna   = build_dna_partner_env(dna_df)

    # Standardize within training set
    scaler_prot = StandardScaler()
    E_prot_tr_scaled = scaler_prot.fit_transform(E_prot_tr)
    E_prot_bench_scaled = scaler_prot.transform(E_prot_bench)

    scaler_dna = StandardScaler()
    E_dna_tr_scaled = scaler_dna.fit_transform(E_dna_tr)

    print(f"  Protein train partner env: {E_prot_tr_scaled.shape}")
    print(f"  Protein bench partner env: {E_prot_bench_scaled.shape}")
    print(f"  DNA train partner env: {E_dna_tr_scaled.shape}")

    os.makedirs("results/stage64", exist_ok=True)
    np.savez_compressed(
        "results/stage64/stage64_partner_environments.npz",
        E_prot_tr=E_prot_tr_scaled,
        E_prot_bench=E_prot_bench_scaled,
        E_dna_tr=E_dna_tr_scaled,
        cols_prot=np.array(cols_prot),
        cols_dna=np.array(cols_dna),
    )
    print("  Saved to results/stage64/stage64_partner_environments.npz")

if __name__ == "__main__":
    main()
