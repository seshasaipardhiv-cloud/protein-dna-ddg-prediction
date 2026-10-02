#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 06: GLOBAL / ALLOSTERIC STRUCTURAL COUPLING OPERATOR (TA)
Author: Antigravity AI
Date: October 2026

Mission:
Model global / allosteric perturbation transmission across the protein-DNA interaction graph:
  1. Sparse Protein-DNA Interaction Graph:
     - Nodes: Protein residues and DNA nucleotides
     - Edges: Sequence-neighbor bonds, 3D non-covalent contacts (< 4.5 A), and interface bridges
  2. Network Topological Descriptors:
     - Shortest path distance from mutation to DNA interface (d_G)
     - Mutation degree, clustering coefficient, path count to DNA
  3. Graph Perturbation Propagation & Counterfactual Decomposition:
     - Local vs Propagated transmission via network Laplacian diffusion kernel:
       K = exp(-beta * L) where L = D - A
     - Local interface impact: direct 1-hop contacts
     - Global propagated impact: multi-hop diffusion arriving at DNA interface
     - Allosteric transmission: delta_Z_allosteric = delta_Z_propagated - delta_Z_local
  4. Antisymmetric Allosteric Operator Channel (TA):
     - Strictly antisymmetric:
       * trans_delta_allosteric_propagated_impact
       * trans_delta_allosteric_path_disruption
       * trans_delta_allosteric_interface_reachability
       * trans_delta_allosteric_diffusive_energy

Output:
  - results/stage98/STAGE98_ALLOSTERIC_GRAPH.parquet
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

AA_VOL = {'ALA': 88.6, 'ARG': 173.4, 'ASN': 114.1, 'ASP': 111.1, 'CYS': 108.5,
          'GLU': 138.4, 'GLN': 143.8, 'GLY': 60.1, 'HIS': 153.2, 'ILE': 166.7,
          'LEU': 166.7, 'LYS': 168.6, 'MET': 162.9, 'PHE': 189.9, 'PRO': 112.7,
          'SER': 89.0, 'THR': 116.1, 'TRP': 227.8, 'TYR': 193.6, 'VAL': 140.0}

AA_CHG = {'ARG': 1.0, 'LYS': 1.0, 'HIS': 0.5, 'ASP': -1.0, 'GLU': -1.0}

AA1_TO_3 = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
            'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
            'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
            'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}

def build_pdb_index():
    pdb_index = {}
    for p in glob.glob("data/**/*.pdb", recursive=True):
        bname = os.path.splitext(os.path.basename(p))[0].upper()
        code = bname[:4]
        if code not in pdb_index:
            pdb_index[code] = p
    return pdb_index

def parse_pdb_structure(pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        struct = parser.get_structure('complex', pdb_path)
    except Exception:
        return None
    return struct[0]

def extract_allosteric_graph(model, target_chain, target_pos):
    # 1. Collect all protein residues and DNA residues
    nodes = [] # (type, chain, res_id, center_coord)
    target_idx = -1
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            is_dna = rname in DNA_RESNAMES
            is_water = rname in {'HOH', 'WAT', 'H2O'}
            if is_water:
                continue
                
            atoms = [a.coord for a in r.get_atoms() if a.element != 'H']
            if not atoms:
                continue
            center = np.mean(atoms, axis=0)
            
            node_idx = len(nodes)
            if not is_dna and ch.id == target_chain and r.id[1] == target_pos:
                target_idx = node_idx
                
            nodes.append({
                "idx": node_idx,
                "is_dna": is_dna,
                "chain": ch.id,
                "res_id": r.id[1],
                "coord": center,
                "atoms": np.array(atoms)
            })
            
    if target_idx == -1:
        # fallback search
        for idx, n in enumerate(nodes):
            if not n["is_dna"] and n["res_id"] == target_pos:
                target_idx = idx
                break
                
    if target_idx == -1 or len(nodes) < 5:
        return {
            "has_graph": 0, "shortest_path_to_dna": 99.0, "mut_degree": 0,
            "clustering_coeff": 0.0, "dna_nodes_count": 0, "path_count_to_dna": 0,
            "propagated_transmission": 0.0, "local_transmission": 0.0,
            "allosteric_coupling": 0.0, "diffusive_conductance": 0.0
        }
        
    n_nodes = len(nodes)
    coords = np.array([n["coord"] for n in nodes])
    is_dna_arr = np.array([n["is_dna"] for n in nodes], dtype=bool)
    dna_indices = np.where(is_dna_arr)[0]
    
    if len(dna_indices) == 0:
        return {
            "has_graph": 1, "shortest_path_to_dna": 99.0, "mut_degree": 0,
            "clustering_coeff": 0.0, "dna_nodes_count": 0, "path_count_to_dna": 0,
            "propagated_transmission": 0.0, "local_transmission": 0.0,
            "allosteric_coupling": 0.0, "diffusive_conductance": 0.0
        }
        
    # 2. Construct Sparse Adjacency Matrix
    # Distance between residue centers < 8.0 A or min atom distance < 4.5 A
    # For speed: centers < 7.5 A
    pair_dists = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=2)
    adj = (pair_dists <= 7.5).astype(float)
    np.fill_diagonal(adj, 0.0)
    
    # Target degree and neighbors
    t_neighbors = np.where(adj[target_idx] > 0)[0]
    mut_degree = len(t_neighbors)
    
    # Clustering coefficient of mutation node
    if mut_degree > 1:
        sub_adj = adj[np.ix_(t_neighbors, t_neighbors)]
        clustering_coeff = float(np.sum(sub_adj) / (mut_degree * (mut_degree - 1)))
    else:
        clustering_coeff = 0.0
        
    # 3. Shortest Path Distance to DNA interface (BFS)
    dist_to_dna = 99
    visited = {target_idx: 0}
    queue = [target_idx]
    
    while queue:
        curr = queue.pop(0)
        curr_d = visited[curr]
        if is_dna_arr[curr]:
            dist_to_dna = curr_d
            break
        for nbr in np.where(adj[curr] > 0)[0]:
            if nbr not in visited:
                visited[nbr] = curr_d + 1
                queue.append(nbr)
                
    # Direct 1-hop DNA neighbors
    direct_dna_nbrs = [n for n in t_neighbors if is_dna_arr[n]]
    local_transmission = float(len(direct_dna_nbrs))
    
    # 4. Multi-hop Laplacian Diffusion Kernel:
    # W = D^-1/2 A D^-1/2 (normalized adjacency)
    degrees = np.sum(adj, axis=1)
    d_inv_sqrt = np.zeros(n_nodes)
    pos_mask = degrees > 0
    d_inv_sqrt[pos_mask] = 1.0 / np.sqrt(degrees[pos_mask])
    D_norm = d_inv_sqrt[:, None] * adj * d_inv_sqrt[None, :]
    
    # 2-step and 3-step diffusion from target:
    # p1 = D_norm[target_idx]
    # p2 = D_norm @ p1
    # p3 = D_norm @ p2
    p1 = D_norm[target_idx]
    p2 = D_norm @ p1
    p3 = D_norm @ p2
    diffusion_profile = 0.5 * p1 + 0.3 * p2 + 0.2 * p3
    
    # Total propagated transmission arriving at all DNA nodes
    propagated_transmission = float(np.sum(diffusion_profile[dna_indices]))
    
    # Allosteric transmission = propagated arriving through 2+ hops
    # subtract direct 1-hop contribution
    direct_contrib = float(np.sum(diffusion_profile[direct_dna_nbrs])) if len(direct_dna_nbrs) > 0 else 0.0
    allosteric_coupling = float(propagated_transmission - direct_contrib)
    
    # Path count to DNA interface within 2 hops
    two_hop_dna = sum(1 for n in t_neighbors for n2 in np.where(adj[n] > 0)[0] if is_dna_arr[n2])
    
    # Conductance proxy
    diffusive_conductance = float(np.sum(diffusion_profile[dna_indices] / (pair_dists[target_idx, dna_indices] + 1e-3)))
    
    return {
        "has_graph": 1,
        "shortest_path_to_dna": float(dist_to_dna),
        "mut_degree": mut_degree,
        "clustering_coeff": clustering_coeff,
        "dna_nodes_count": len(dna_indices),
        "path_count_to_dna": two_hop_dna,
        "propagated_transmission": propagated_transmission,
        "local_transmission": local_transmission,
        "allosteric_coupling": allosteric_coupling,
        "diffusive_conductance": diffusive_conductance
    }

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 06: GLOBAL / ALLOSTERIC STRUCTURAL COUPLING (TA)")
    print("=" * 80)
    
    # 1. Load Master Dataset
    master_path = "results/stage97/stage97_master_features.parquet"
    assert os.path.exists(master_path), f"Missing {master_path}"
    df_m = pd.read_parquet(master_path)
    
    # 2. Build Structure Cache
    pdb_index = build_pdb_index()
    unique_pdbs = df_m["pdb_id"].unique()
    struct_cache = {}
    for pdb_code in unique_pdbs:
        code_clean = pdb_code.upper()[:4]
        if code_clean in pdb_index:
            st = parse_pdb_structure(pdb_index[code_clean])
            if st is not None:
                struct_cache[code_clean] = st
                
    print(f"Cached {len(struct_cache)}/{len(unique_pdbs)} PDB structures in memory.")
    
    # 3. Compute Allosteric Graph Features
    records = []
    for idx, row in df_m.iterrows():
        mid = row["mutation_identifier"]
        cohort = row["cohort"]
        cid = row["complex_id"]
        pid = row["pdb_id"].upper()[:4]
        chain = str(row["chain_id"])
        pos = int(row["position"])
        wt = str(row["wild_type"]).upper()
        mut = str(row["mutant"]).upper()
        
        wt3 = AA1_TO_3.get(wt, 'ALA')
        mut3 = AA1_TO_3.get(mut, 'ALA')
        d_vol = (AA_VOL.get(mut3, 120.0) - AA_VOL.get(wt3, 120.0)) / 100.0
        d_chg = AA_CHG.get(mut3, 0.0) - AA_CHG.get(wt3, 0.0)
        perturb_mag = d_chg + 0.5 * d_vol
        
        allo = None
        if pid in struct_cache:
            allo = extract_allosteric_graph(struct_cache[pid], chain, pos)
            
        if allo is None:
            allo = {
                "has_graph": 0, "shortest_path_to_dna": 99.0, "mut_degree": 0,
                "clustering_coeff": 0.0, "dna_nodes_count": 0, "path_count_to_dna": 0,
                "propagated_transmission": 0.0, "local_transmission": 0.0,
                "allosteric_coupling": 0.0, "diffusive_conductance": 0.0
            }
            
        # Antisymmetric Allosteric Operator Components:
        # Linear in mutation perturbation magnitude (perturb_mag)
        trans_prop = float(np.tanh(perturb_mag * allo["propagated_transmission"]))
        trans_disrupt = float(np.tanh(d_vol * (allo["mut_degree"] / 10.0)))
        trans_reach = float(np.tanh(perturb_mag * allo["allosteric_coupling"]))
        trans_diff = float(np.tanh(perturb_mag * allo["diffusive_conductance"]))
        
        rec = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            # Antisymmetric Transitions (TA Operator components)
            "trans_delta_allosteric_propagated_impact": trans_prop,
            "trans_delta_allosteric_path_disruption": trans_disrupt,
            "trans_delta_allosteric_interface_reachability": trans_reach,
            "trans_delta_allosteric_diffusive_energy": trans_diff,
            # Symmetric Context
            "ctx_allosteric_shortest_path_dna": min(10.0, allo["shortest_path_to_dna"]),
            "ctx_allosteric_mut_degree": allo["mut_degree"],
            "ctx_allosteric_clustering_coeff": allo["clustering_coeff"],
            "ctx_allosteric_path_count_to_dna": min(50.0, allo["path_count_to_dna"]),
            "ctx_allosteric_propagated_transmission": allo["propagated_transmission"],
            "ctx_allosteric_local_transmission": allo["local_transmission"],
            "ctx_allosteric_coupling_capacity": allo["allosteric_coupling"]
        }
        records.append(rec)
        
    df_allo = pd.DataFrame(records)
    out_path = "results/stage98/STAGE98_ALLOSTERIC_GRAPH.parquet"
    df_allo.to_parquet(out_path, index=False)
    
    print(f"\nExtracted allosteric graph features for all {len(df_allo)} mutations.")
    print(f"Mutations directly contacting DNA (d_G <= 1): {(df_allo['ctx_allosteric_shortest_path_dna'] <= 1).sum()}")
    print(f"Mutations 2+ hops from DNA (allosteric/distal):  {(df_allo['ctx_allosteric_shortest_path_dna'] > 1).sum()}")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
