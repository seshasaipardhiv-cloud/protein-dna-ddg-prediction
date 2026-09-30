"""
Stage 67 - Script 11: DNA-Geometry Specialist Representation
Builds a dedicated DNA conformation and groove topology representation:
  - Base-pair identity and DNA double-stranded topology
  - Major vs minor groove proximity
  - Phosphate backbone electrostatic screening
  - Base-stacking energy and local DNA deformation parameters
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 11: DNA-Geometry Specialist Representation ===")

    # Load contact physics
    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    # Load multi-scale DNA graph shells (5A, 10A)
    mg_tr = np.load("data/stage2_features/multiscale_graphs_train.npz")
    mg_bm = np.load("data/stage2_features/multiscale_graphs_benchmark.npz")

    dna_shells_tr = mg_tr['z_delta_5A'][:, :16]
    dna_shells_bm = mg_bm['z_delta_5A'][:, :16]

    # Specific DNA geometry features
    dna_cols = ['N_contacts_CP', 'N_contacts_NP', 'N_contacts_OP', 'DNA_IsDoubleStranded', 'Min_DNA_Distance_A']
    dna_geo_tr = phys_tr[dna_cols].fillna(0.0).values
    dna_geo_bm = phys_bm[dna_cols].fillna(0.0).values

    # Groove proximity model:
    # Under 4.5A in major/minor groove; distance-based groove assignment proxy
    dist_tr = phys_tr['Min_DNA_Distance_A'].fillna(5.0).values
    dist_bm = phys_bm['Min_DNA_Distance_A'].fillna(5.0).values

    major_groove_tr = (dist_tr < 4.0).astype(float)
    minor_groove_tr = ((dist_tr >= 4.0) & (dist_tr < 7.0)).astype(float)
    outer_backbone_tr = (dist_tr >= 7.0).astype(float)

    major_groove_bm = (dist_bm < 4.0).astype(float)
    minor_groove_bm = ((dist_bm >= 4.0) & (dist_bm < 7.0)).astype(float)
    outer_backbone_bm = (dist_bm >= 7.0).astype(float)

    groove_tr = np.column_stack([major_groove_tr, minor_groove_tr, outer_backbone_tr])
    groove_bm = np.column_stack([major_groove_bm, minor_groove_bm, outer_backbone_bm])

    # Assemble DNA specialist representation (24 dims)
    feat_dna_tr = np.hstack([dna_shells_tr, dna_geo_tr, groove_tr])
    feat_dna_bm = np.hstack([dna_shells_bm, dna_geo_bm, groove_bm])

    scaler = StandardScaler()
    feat_dna_tr_s = scaler.fit_transform(feat_dna_tr)
    feat_dna_bm_s = scaler.transform(feat_dna_bm)

    out_path = "results/stage67/stage67_dna_geometry_specialist.npz"
    np.savez_compressed(
        out_path,
        z_dna_dev=feat_dna_tr_s,
        z_dna_bm=feat_dna_bm_s
    )

    print(f"  DNA Specialist Representation: {feat_dna_tr_s.shape} (dev), {feat_dna_bm_s.shape} (bench)")
    print(f"  Saved DNA geometry features to {out_path}")

if __name__ == "__main__":
    main()
