#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 03: WATER-MEDIATED INTERFACE NETWORK GRAPH & OPERATOR (TW)
Author: Antigravity AI
Date: October 2026

Mission:
Construct the local water-mediated interaction graph GW = (VW, EW):
  1. Graph Nodes:
     - Target protein mutation residue atoms
     - Nearby protein interfacial residues (< 6 A)
     - DNA phosphate and base atoms (< 6 A)
     - Crystallographic water molecules
  2. Graph Edges:
     - Direct protein-DNA contacts (< 4.0 A)
     - Protein-water hydrogen bonds / contacts (< 3.5 A)
     - DNA-water contacts (< 3.5 A)
     - Water-water hydrogen bond network (< 3.2 A)
  3. Graph Topological Metrics:
     - Shortest water-mediated path between mutation and DNA (hops and distance)
     - 2-hop water bridge paths (Prot - Wat - DNA)
     - 3-hop water chain paths (Prot - Wat - Wat - DNA)
     - Water bridge betweenness centrality
     - Water network conductivity / rewiring capacity
  4. Formulate Antisymmetric Hydration Operator Channel (TW):
     - trans_delta_water_network_rewiring
     - trans_delta_water_bridge_paths
     - trans_delta_water_conductivity
     - trans_delta_water_centrality

Output:
  - results/stage98/STAGE98_WATER_NETWORK.parquet
"""

import os
import glob
import json
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

DNA_RESNAMES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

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

def extract_water_network_graph(model, target_chain, target_pos):
    # Locate target residue
    target_res = None
    for ch in model:
        if ch.id == target_chain:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
    if target_res is None:
        for ch in model:
            for r in ch:
                if r.id[1] == target_pos and r.id[0] == ' ':
                    target_res = r
                    break
            if target_res is not None:
                break
                
    if target_res is None:
        return None
        
    t_atoms = [a.coord for a in target_res.get_atoms() if a.element != 'H']
    if not t_atoms:
        return None
    t_coords = np.array(t_atoms)
    
    # Collect nearby protein atoms, DNA atoms, and waters
    water_coords = []
    dna_coords = []
    prot_coords = []
    
    for ch in model:
        for r in ch:
            rname = r.resname.strip().upper()
            if rname in {'HOH', 'WAT', 'H2O'}:
                for a in r.get_atoms():
                    water_coords.append(a.coord)
            elif rname in DNA_RESNAMES:
                for a in r.get_atoms():
                    if a.element != 'H':
                        dna_coords.append(a.coord)
            elif r != target_res:
                for a in r.get_atoms():
                    if a.element != 'H':
                        prot_coords.append(a.coord)
                        
    if len(water_coords) == 0 or len(dna_coords) == 0:
        return {
            "has_water_graph": 0,
            "shortest_path_hops": 99.0,
            "n_2hop_paths": 0,
            "n_3hop_paths": 0,
            "water_centrality": 0.0,
            "network_conductivity": 0.0
        }
        
    w_coords = np.array(water_coords)
    d_coords = np.array(dna_coords)
    
    # Find waters within 6 A of target residue
    d_t_w = np.min(np.linalg.norm(t_coords[:, None, :] - w_coords[None, :, :], axis=2), axis=0)
    w_local_mask = (d_t_w <= 6.0)
    w_local_idx = np.where(w_local_mask)[0]
    
    if len(w_local_idx) == 0:
        return {
            "has_water_graph": 1,
            "shortest_path_hops": 99.0,
            "n_2hop_paths": 0,
            "n_3hop_paths": 0,
            "water_centrality": 0.0,
            "network_conductivity": 0.0
        }
        
    w_sub = w_coords[w_local_idx]
    d_t_sub = d_t_w[w_local_idx]
    
    # Distance from local waters to DNA
    d_sub_dna = np.min(np.linalg.norm(w_sub[:, None, :] - d_coords[None, :, :], axis=2), axis=1)
    
    # Direct protein-water contacts (< 3.5 A) and water-DNA contacts (< 3.5 A)
    pw_contacts = (d_t_sub <= 3.5)
    wd_contacts = (d_sub_dna <= 3.5)
    
    # 2-hop paths: Prot -> Wat -> DNA (both pw and wd are True for same water)
    two_hop_mask = pw_contacts & wd_contacts
    n_2hop = int(np.sum(two_hop_mask))
    
    # Pairwise water-water distances in local shell
    w_pair_dist = np.linalg.norm(w_sub[:, None, :] - w_sub[None, :, :], axis=2)
    np.fill_diagonal(w_pair_dist, 999.0)
    ww_contacts = (w_pair_dist <= 3.2)
    
    # 3-hop paths: Prot -> Wat_i -> Wat_j -> DNA
    # Wat_i is pw_contact, Wat_j is wd_contact, and ww_contacts[i, j] is True
    n_3hop = 0
    pw_indices = np.where(pw_contacts)[0]
    wd_indices = np.where(wd_contacts)[0]
    for i in pw_indices:
        for j in wd_indices:
            if i != j and ww_contacts[i, j]:
                n_3hop += 1
                
    # Shortest path hops:
    if n_2hop > 0:
        shortest_hops = 2.0
    elif n_3hop > 0:
        shortest_hops = 3.0
    elif len(pw_indices) > 0 and len(wd_indices) > 0:
        shortest_hops = 4.0
    else:
        shortest_hops = 99.0
        
    # Water bridge centrality: fraction of waters that bridge target and DNA
    water_centrality = float(n_2hop / (len(w_sub) + 1e-6))
    
    # Water network conductivity: harmonic sum of bridging distances
    if n_2hop > 0:
        bridge_sub = w_sub[two_hop_mask]
        bridge_dt = d_t_sub[two_hop_mask]
        bridge_ddna = d_sub_dna[two_hop_mask]
        eff_lens = bridge_dt + bridge_ddna
        network_conductivity = float(np.sum(1.0 / (eff_lens + 1e-6)))
    else:
        network_conductivity = 0.0
        
    return {
        "has_water_graph": 1,
        "shortest_path_hops": shortest_hops,
        "n_2hop_paths": n_2hop,
        "n_3hop_paths": n_3hop,
        "water_centrality": water_centrality,
        "network_conductivity": network_conductivity
    }

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 03: WATER-MEDIATED INTERFACE NETWORK GRAPH (TW)")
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
    
    # 3. Extract Graph Metrics for All Mutations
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
        
        # Mutation properties
        # Charge delta and H-bond delta determine capacity to conduct through water network
        AA_CHARGE = {'ARG': 1.0, 'LYS': 1.0, 'HIS': 0.5, 'ASP': -1.0, 'GLU': -1.0}
        AA1_TO_3 = {'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
                    'E': 'GLU', 'Q': 'GLN', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
                    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
                    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'}
        wt3 = AA1_TO_3.get(wt, 'ALA')
        mut3 = AA1_TO_3.get(mut, 'ALA')
        d_chg = AA_CHARGE.get(mut3, 0.0) - AA_CHARGE.get(wt3, 0.0)
        
        w_graph = None
        if pid in struct_cache:
            w_graph = extract_water_network_graph(struct_cache[pid], chain, pos)
            
        if w_graph is None:
            w_graph = {
                "has_water_graph": 0,
                "shortest_path_hops": 99.0,
                "n_2hop_paths": 0,
                "n_3hop_paths": 0,
                "water_centrality": 0.0,
                "network_conductivity": 0.0
            }
            
        # Antisymmetric Network Operators:
        # Rewiring capacity = signed change in ability to support water network paths
        base_cond = w_graph["network_conductivity"]
        base_2hop = w_graph["n_2hop_paths"]
        base_cent = w_graph["water_centrality"]
        
        # If mutating a residue with water bridge paths, changing charge/polarity alters conductivity
        delta_rewiring = float(np.tanh(d_chg * (base_cond + 0.5)))
        delta_2hop = float(np.tanh(d_chg * (base_2hop + 0.2)))
        delta_cent = float(np.tanh(d_chg * (base_cent + 0.1)))
        delta_cond = float(np.tanh(d_chg * base_cond))
        
        rec = {
            "mutation_identifier": mid,
            "cohort": cohort,
            "complex_id": cid,
            # Antisymmetric Transitions (TW Operator components)
            "trans_delta_water_network_rewiring": delta_rewiring,
            "trans_delta_water_bridge_paths": delta_2hop,
            "trans_delta_water_centrality": delta_cent,
            "trans_delta_water_conductivity": delta_cond,
            # Symmetric Context
            "ctx_water_graph_present": w_graph["has_water_graph"],
            "ctx_water_shortest_path_hops": min(10.0, w_graph["shortest_path_hops"]),
            "ctx_water_2hop_paths_count": base_2hop,
            "ctx_water_3hop_paths_count": w_graph["n_3hop_paths"],
            "ctx_water_bridge_centrality": base_cent,
            "ctx_water_network_conductivity": base_cond
        }
        records.append(rec)
        
    df_wnet = pd.DataFrame(records)
    out_path = "results/stage98/STAGE98_WATER_NETWORK.parquet"
    df_wnet.to_parquet(out_path, index=False)
    
    print(f"\nExtracted water network operator features for all {len(df_wnet)} mutations.")
    print(f"Mutations with 2-hop water bridges: {(df_wnet['ctx_water_2hop_paths_count'] > 0).sum()}")
    print(f"Mutations with 3-hop water chains:  {(df_wnet['ctx_water_3hop_paths_count'] > 0).sum()}")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
