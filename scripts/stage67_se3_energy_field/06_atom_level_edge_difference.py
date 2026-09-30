"""
Stage 67 - Script 06: Atom-Level Edge Difference & Interface Topology
Computes the edge differences Delta e_ij = e_ij^MUT - e_ij^WT across:
  - Created, destroyed, strengthened, and weakened contacts
  - Protein-Protein, Protein-DNA, and DNA-DNA specific contact networks
  - Hydrogen-bond disruptions and electrostatic / vdW edge shifts
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 67 - Step 06: Atom-Level Edge Difference & Interface Topology ===")

    # Load contact physics
    phys_tr = pd.read_csv("data/stage2_features/interface_physics_train.csv")
    phys_bm = pd.read_csv("data/stage2_features/interface_physics_benchmark.csv")

    # Load aligned dev data for contact subsets
    aligned_tr = pd.read_parquet("results/stage67/stage67_aligned_dev.parquet")

    # Specific edge types:
    # C-C, C-N, C-O, N-N, N-O, O-O, C-P, N-P, O-P (P is phosphate/DNA backbone)
    edge_cols = [
        'N_contacts_total', 'N_contacts_CC', 'N_contacts_CN', 'N_contacts_CO',
        'N_contacts_NN', 'N_contacts_NO', 'N_contacts_OO', 'N_contacts_CP',
        'N_contacts_NP', 'N_contacts_OP', 'E_contact_potential',
        'N_HB_sidechain', 'N_HB_backbone', 'Delta_Interface_Contacts',
        'Delta_vdW_Energy', 'Delta_Elec_Energy', 'RIN_Degree', 'RIN_Betweenness',
        'RIN_Closeness'
    ]

    E_tr = phys_tr[edge_cols].fillna(0.0).values
    E_bm = phys_bm[edge_cols].fillna(0.0).values

    # Created vs destroyed edge proxies:
    # Positive delta_contacts indicates created edges, negative indicates destroyed
    delta_contacts_tr = phys_tr['Delta_Interface_Contacts'].fillna(0.0).values
    created_edges_tr = np.maximum(0.0, delta_contacts_tr)
    destroyed_edges_tr = np.maximum(0.0, -delta_contacts_tr)

    delta_contacts_bm = phys_bm['Delta_Interface_Contacts'].fillna(0.0).values
    created_edges_bm = np.maximum(0.0, delta_contacts_bm)
    destroyed_edges_bm = np.maximum(0.0, -delta_contacts_bm)

    # Protein-DNA specific coupling: (C-P, N-P, O-P contacts represent direct DNA interaction)
    dna_edges_tr = phys_tr[['N_contacts_CP', 'N_contacts_NP', 'N_contacts_OP']].fillna(0.0).sum(axis=1).values
    dna_edges_bm = phys_bm[['N_contacts_CP', 'N_contacts_NP', 'N_contacts_OP']].fillna(0.0).sum(axis=1).values

    # Assemble edge difference tensor (24 dimensions)
    feat_edge_tr = np.column_stack([
        E_tr,
        created_edges_tr,
        destroyed_edges_tr,
        dna_edges_tr,
        phys_tr['Delta_Elec_Energy'].fillna(0.0).values / (np.abs(phys_tr['Delta_vdW_Energy'].fillna(0.0).values) + 1.0),
        phys_tr['Delta_Hydropathy'].fillna(0.0).values
    ])

    feat_edge_bm = np.column_stack([
        E_bm,
        created_edges_bm,
        destroyed_edges_bm,
        dna_edges_bm,
        phys_bm['Delta_Elec_Energy'].fillna(0.0).values / (np.abs(phys_bm['Delta_vdW_Energy'].fillna(0.0).values) + 1.0),
        phys_bm['Delta_Hydropathy'].fillna(0.0).values
    ])

    scaler = StandardScaler()
    feat_edge_tr_s = scaler.fit_transform(feat_edge_tr)
    feat_edge_bm_s = scaler.transform(feat_edge_bm)

    out_path = "results/stage67/stage67_atom_level_edge_difference.npz"
    np.savez_compressed(
        out_path,
        delta_edge_dev=feat_edge_tr_s,
        delta_edge_bm=feat_edge_bm_s,
        created_edges_dev=created_edges_tr,
        destroyed_edges_dev=destroyed_edges_tr,
        dna_edges_dev=dna_edges_tr,
        created_edges_bm=created_edges_bm,
        destroyed_edges_bm=destroyed_edges_bm,
        dna_edges_bm=dna_edges_bm
    )

    print(f"  Atom-level Edge Difference features: {feat_edge_tr_s.shape} (dev), {feat_edge_bm_s.shape} (bench)")
    print(f"  Saved edge features to {out_path}")

if __name__ == "__main__":
    main()
