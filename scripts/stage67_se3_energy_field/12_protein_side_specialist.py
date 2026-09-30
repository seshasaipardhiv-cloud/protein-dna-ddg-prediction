"""
Stage 67 - Script 12: Protein-Side Specialist Representation
Builds a dedicated protein conformation and side-chain environment representation:
  - Secondary structure conformation (Alpha helix, Beta sheet, Turn, Coil)
  - Burial and solvent accessibility (RSA complex, RSA free, Delta SASA)
  - Sidechain volume, hydropathy, charge, and pI transformation
  - Local backbone flexibility and residue interaction network degree
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 12: Protein-Side Specialist Representation ===")

    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    p65 = np.load("results/stage65/stage65_protein_environment.npz")
    p_env_tr = p65['E_tr_scaled'][:, :16]
    p_env_bm = p65['E_b_scaled'][:, :16]

    prot_cols = [
        'SS_Helix', 'SS_Sheet', 'SS_Turn', 'SS_Coil',
        'RSA_complex', 'RSA_free', 'Delta_ASA_binding', 'WT_SASA_A2', 'Delta_SASA_A2',
        'Delta_Hydropathy', 'Delta_Volume', 'Delta_Charge', 'Delta_pI', 'Delta_MW',
        'RIN_Closeness', 'RIN_Degree'
    ]

    p_geo_tr = phys_tr[prot_cols].fillna(0.0).values
    p_geo_bm = phys_bm[prot_cols].fillna(0.0).values

    # Assemble protein specialist (32 dims)
    feat_prot_tr = np.hstack([p_env_tr, p_geo_tr])
    feat_prot_bm = np.hstack([p_env_bm, p_geo_bm])

    scaler = StandardScaler()
    feat_prot_tr_s = scaler.fit_transform(feat_prot_tr)
    feat_prot_bm_s = scaler.transform(feat_prot_bm)

    out_path = "results/stage67/stage67_protein_side_specialist.npz"
    np.savez_compressed(
        out_path,
        z_prot_dev=feat_prot_tr_s,
        z_prot_bm=feat_prot_bm_s
    )

    print(f"  Protein Specialist Representation: {feat_prot_tr_s.shape} (dev), {feat_prot_bm_s.shape} (bench)")
    print(f"  Saved protein specialist features to {out_path}")

if __name__ == "__main__":
    main()
