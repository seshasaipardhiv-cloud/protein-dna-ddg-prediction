"""
Stage 72 - Script 06: Universal Mutation Operator Factorization
Constructs the explicit tripartite mutation operator O = WT -> MUT:
  1. Chemical Component: Delta charge, volume, hydropathy, polarity, donors, acceptors, aromaticity, pI, MW, blosum62.
  2. Geometric Component: Delta SASA, ASA binding, contacts, clashes, flexibility, secondary structure.
  3. Interface Component: Delta vdW energy, electrostatic energy, contact potential, H-bonds lost/gained.
Decomposes each component into orthogonal latent operator factors.
Outputs:
  results/stage72/STAGE72_OPERATOR_FACTORS.csv
  results/stage72/stage72_operator_metadata.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 06: Universal Mutation Operator Factorization ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    chem_cols = [
        'delta_charge', 'delta_volume', 'delta_hydropathy', 'delta_polarity',
        'delta_donors', 'delta_acceptors', 'delta_aromatic', 'delta_pI',
        'delta_mw', 'blosum62_score', 'is_to_alanine', 'is_from_alanine'
    ]
    
    geom_cols = [
        'delta_sasa', 'delta_asa_binding', 'delta_interface_contacts',
        'delta_severe_clashes', 'unfolding_proxy', 'delta_cf_helix', 'delta_cf_sheet'
    ]
    
    iface_cols = [
        'delta_vdw_energy', 'delta_elec_energy', 'e_contact_potential',
        'total_delta_energy', 'delta_hb_sidechain', 'hb_lost', 'hb_gained'
    ]
    
    # Scale each subspace
    scaler = StandardScaler()
    O_chem = scaler.fit_transform(df_dev[chem_cols].values)
    O_geom = scaler.fit_transform(df_dev[geom_cols].values)
    O_iface = scaler.fit_transform(df_dev[iface_cols].values)
    
    # Extract top 3 orthogonal factors for each component
    pca_chem = PCA(n_components=3, random_state=42).fit(O_chem)
    pca_geom = PCA(n_components=3, random_state=42).fit(O_geom)
    pca_iface = PCA(n_components=3, random_state=42).fit(O_iface)
    
    F_chem = pca_chem.transform(O_chem)
    F_geom = pca_geom.transform(O_geom)
    F_iface = pca_iface.transform(O_iface)
    
    out_df = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "f_chem_1": F_chem[:, 0],
        "f_chem_2": F_chem[:, 1],
        "f_chem_3": F_chem[:, 2],
        "f_geom_1": F_geom[:, 0],
        "f_geom_2": F_geom[:, 1],
        "f_geom_3": F_geom[:, 2],
        "f_iface_1": F_iface[:, 0],
        "f_iface_2": F_iface[:, 1],
        "f_iface_3": F_iface[:, 2]
    })
    
    out_file = "results/stage72/STAGE72_OPERATOR_FACTORS.csv"
    out_df.to_csv(out_file, index=False)
    print(f"  Saved operator factors: {out_file}")
    
    meta = {
        "chemical_explained_var": list(map(float, pca_chem.explained_variance_ratio_)),
        "geometric_explained_var": list(map(float, pca_geom.explained_variance_ratio_)),
        "interface_explained_var": list(map(float, pca_iface.explained_variance_ratio_)),
        "total_chemical_var": float(np.sum(pca_chem.explained_variance_ratio_)),
        "total_geometric_var": float(np.sum(pca_geom.explained_variance_ratio_)),
        "total_interface_var": float(np.sum(pca_iface.explained_variance_ratio_))
    }
    with open("results/stage72/stage72_operator_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Chemical 3-factor var: {meta['total_chemical_var']*100:.1f}%")
    print(f"  Geometric 3-factor var: {meta['total_geometric_var']*100:.1f}%")
    print(f"  Interface 3-factor var: {meta['total_interface_var']*100:.1f}%")

if __name__ == "__main__":
    main()
