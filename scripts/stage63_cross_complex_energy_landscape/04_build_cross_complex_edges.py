"""
Stage 63 - Script 04: Build Cross-Complex Edges
Constructs strictly cross-complex mutation graph G = (V, E) with pairwise edge distances:
  d_chem, d_geom, d_mechanism, d_interaction, d_transformation.
Excludes all same-PDB edges to guarantee cross-complex generalization.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

def main():
    print("=== Stage 63 - Step 04: Build Cross-Complex Edges ===")
    
    nodes_path = "results/stage63/stage63_mutation_nodes.parquet"
    df = pd.read_parquet(nodes_path)
    N = len(df)
    complexes = np.asarray(df['complex_id'])
    
    # 1. Feature subspaces
    chem_cols = ['delta_volume', 'delta_hydropathy', 'delta_charge', 'delta_polarity', 'delta_aromatic']
    geom_cols = ['wt_sasa', 'mut_sasa', 'delta_sasa', 'min_dna_distance']
    mech_cols = ['total_contacts', 'contact_density', 'polar_contacts', 'nonpolar_contacts', 'hb_total']
    inter_cols = ['delta_elec_energy', 'delta_vdw_energy']
    
    X_chem = StandardScaler().fit_transform(df[chem_cols].values)
    X_geom = StandardScaler().fit_transform(df[geom_cols].values)
    X_mech = StandardScaler().fit_transform(df[mech_cols].values)
    X_inter = StandardScaler().fit_transform(df[inter_cols].values)
    
    # Transformation category distance
    mutations = np.asarray(df['mutation'])
    
    print("Computing pairwise distance matrices across 5 physical dimensions...")
    D_chem = cdist(X_chem, X_chem, metric='euclidean')
    D_geom = cdist(X_geom, X_geom, metric='euclidean')
    D_mech = cdist(X_mech, X_mech, metric='euclidean')
    D_inter = cdist(X_inter, X_inter, metric='euclidean')
    
    # Transformation distance: 0 if exact same mutation, 0.5 if same wild-type, 1.0 otherwise
    wt_arr = np.asarray(df['wild_type'])
    mut_arr = np.asarray(df['mutant'])
    same_mut = (mutations[:, None] == mutations[None, :])
    same_wt = (wt_arr[:, None] == wt_arr[None, :])
    D_trans = np.where(same_mut, 0.0, np.where(same_wt, 0.5, 1.0))
    
    # Cross-complex mask (strictly True only if complexes are different)
    cross_mask = (complexes[:, None] != complexes[None, :])
    
    # Composite distance
    D_composite = (0.25 * (D_chem / np.median(D_chem)) +
                   0.20 * (D_geom / np.median(D_geom)) +
                   0.20 * (D_mech / np.median(D_mech)) +
                   0.15 * (D_inter / (np.median(D_inter) + 1e-4)) +
                   0.20 * D_trans)
                   
    # Mask out same-complex edges by setting distance to infinity
    D_composite[~cross_mask] = np.inf
    
    # Similarity matrix
    S = np.exp(-0.5 * (D_composite ** 2))
    S[~cross_mask] = 0.0
    
    # Retain top K=50 cross-complex neighbors per node
    K_neighbors = 50
    A = np.zeros((N, N), dtype=np.float32)
    top_edges_src = []
    top_edges_dst = []
    top_edges_weight = []
    
    for i in range(N):
        sim_row = S[i].copy()
        # Top K non-zero entries
        top_idx = np.argsort(sim_row)[-K_neighbors:]
        # Normalize weights
        row_sum = np.sum(sim_row[top_idx])
        if row_sum > 1e-6:
            norm_weights = sim_row[top_idx] / row_sum
            A[i, top_idx] = norm_weights
            for j, w in zip(top_idx, norm_weights):
                if w > 1e-5:
                    top_edges_src.append(i)
                    top_edges_dst.append(j)
                    top_edges_weight.append(w)
                    
    top_edges_src = np.array(top_edges_src, dtype=np.int32)
    top_edges_dst = np.array(top_edges_dst, dtype=np.int32)
    top_edges_weight = np.array(top_edges_weight, dtype=np.float32)
    
    print(f"Constructed cross-complex graph:")
    print(f"  Nodes: {N}")
    print(f"  Directed cross-complex edges: {len(top_edges_src)}")
    print(f"  Mean degree: {len(top_edges_src) / N:.1f}")
    print(f"  Same-PDB edges: {np.sum(complexes[top_edges_src] == complexes[top_edges_dst])} (Strictly 0)")
    
    out_npz = "results/stage63/stage63_mutation_graph.npz"
    np.savez_compressed(
        out_npz,
        adjacency_matrix=A,
        edges_src=top_edges_src,
        edges_dst=top_edges_dst,
        edges_weight=top_edges_weight,
        node_complexes=complexes,
        node_mutations=mutations
    )
    print(f"Saved mutation graph to {out_npz}")

if __name__ == "__main__":
    main()
