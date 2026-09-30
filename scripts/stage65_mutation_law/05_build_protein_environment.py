"""
Stage 65 - Script 05: Build Protein Local Environment Equation
Decomposes the local protein structural environment into 7 distinct relational sub-equations:
  E_total = E_geometry + E_contacts + E_electrostatics + E_hbonds + E_packing + E_solvation + E_dynamics

Extracts concentric distance shell profiles (2A, 3A, 4A, 5A, 6A, 8A).
Standardizes features within development set.

Outputs: results/stage65/stage65_protein_environment.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def extract_env_components(df):
    # 1. Geometry & Distance Shells
    geom_cols = ['min_dna_distance', 'contact_bin_2A', 'contact_bin_3A', 'contact_bin_4A',
                 'contact_bin_5A', 'contact_bin_6A', 'contact_bin_8A', 'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil']
    geom_avail = [c for c in geom_cols if c in df.columns]
    E_geom = df[geom_avail].fillna(0.0).values.astype(np.float32)

    # 2. Contacts
    cont_cols = ['total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts',
                 'contacts_CC', 'contacts_CN', 'contacts_CO', 'contacts_NN', 'contacts_NO',
                 'contacts_OO', 'contacts_CP', 'contacts_NP', 'contacts_OP', 'is_direct_contact']
    cont_avail = [c for c in cont_cols if c in df.columns]
    E_cont = df[cont_avail].fillna(0.0).values.astype(np.float32)

    # 3. Electrostatics
    elec_cols = ['delta_elec_energy', 'e_contact_potential']
    elec_avail = [c for c in elec_cols if c in df.columns]
    E_elec = df[elec_avail].fillna(0.0).values.astype(np.float32)

    # 4. H-bonds
    hb_cols = ['hb_total', 'hb_sidechain_wt', 'hb_sidechain_mut', 'delta_hb_sidechain',
               'hb_backbone', 'hb_lost', 'hb_gained', 'is_hb_disrupted', 'sc_donors_wt',
               'sc_donors_mut', 'sc_acceptors_wt', 'sc_acceptors_mut']
    hb_avail = [c for c in hb_cols if c in df.columns]
    E_hb = df[hb_avail].fillna(0.0).values.astype(np.float32)

    # 5. Packing & Clashes
    pack_cols = ['raw_severe_clashes', 'relaxed_severe_clashes', 'delta_severe_clashes',
                 'unfolding_proxy', 'total_delta_energy', 'delta_vdw_energy']
    pack_avail = [c for c in pack_cols if c in df.columns]
    E_pack = df[pack_avail].fillna(0.0).values.astype(np.float32)

    # 6. Solvation & SASA
    solv_cols = ['wt_sasa', 'mut_sasa', 'delta_sasa', 'rsa_complex', 'rsa_free',
                 'delta_asa_binding', 'is_buried_complex', 'is_exposed_complex',
                 'is_interface_buried', 'interface_exclusion']
    solv_avail = [c for c in solv_cols if c in df.columns]
    E_solv = df[solv_avail].fillna(0.0).values.astype(np.float32)

    # 7. Network Dynamics
    dyn_cols = ['rin_degree', 'rin_closeness', 'rin_betweenness', 'is_network_hub']
    dyn_avail = [c for c in dyn_cols if c in df.columns]
    E_dyn = df[dyn_avail].fillna(0.0).values.astype(np.float32)

    return E_geom, E_cont, E_elec, E_hb, E_pack, E_solv, E_dyn

def main():
    print("=== Stage 65 - Step 05: Build Protein Local Environment ===")

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    bench_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

    G_tr, C_tr, El_tr, H_tr, P_tr, S_tr, D_tr = extract_env_components(dev_df)
    G_b, C_b, El_b, H_b, P_b, S_b, D_b       = extract_env_components(bench_pda)

    E_full_tr = np.hstack([G_tr, C_tr, El_tr, H_tr, P_tr, S_tr, D_tr])
    E_full_b  = np.hstack([G_b, C_b, El_b, H_b, P_b, S_b, D_b])

    scaler = StandardScaler()
    E_tr_scaled = scaler.fit_transform(E_full_tr)
    E_b_scaled  = scaler.transform(E_full_b)

    print(f"  Protein environment features: {E_tr_scaled.shape[1]}")
    print(f"    Geometry:       {G_tr.shape[1]}")
    print(f"    Contacts:       {C_tr.shape[1]}")
    print(f"    Electrostatics: {El_tr.shape[1]}")
    print(f"    H-bonds:        {H_tr.shape[1]}")
    print(f"    Packing:        {P_tr.shape[1]}")
    print(f"    Solvation:      {S_tr.shape[1]}")
    print(f"    Dynamics:       {D_tr.shape[1]}")

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_protein_environment.npz",
        E_tr_scaled=E_tr_scaled,
        E_b_scaled=E_b_scaled,
        E_full_tr=E_full_tr,
        E_full_b=E_full_b
    )
    print("  Saved protein environment to results/stage65/stage65_protein_environment.npz")

if __name__ == "__main__":
    main()
