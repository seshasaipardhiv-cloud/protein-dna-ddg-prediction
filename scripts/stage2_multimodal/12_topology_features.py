"""
12_topology_features.py
Computes graph network topology and interface geometric features:
  - Degree centrality, clustering coefficient, local graph density
  - Min distance to interface (protein residue to DNA / DNA base to protein)
  - Interface location classification (core, rim, non_interface)
  - Normalized B-factor / local flexibility
  - Saves to data/unified_2026/stage2/topology/mutation_topology_features.parquet & .csv
"""

import os
import sys
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch
import networkx as nx

def compute_topology():
    print("=== [STAGE 2 - STEP 12] Computing Network Topology & Interface Geometry Features ===")
    out_dir = "data/unified_2026/stage2/topology"
    os.makedirs(out_dir, exist_ok=True)
    
    clean_pool = pd.read_parquet("data/unified_2026/stage1_1/canonical_clean_train_pool.parquet")
    struct_cat = pd.read_parquet("data/unified_2026/stage2/structures/structure_catalog.parquet")
    pdb_path_map = dict(zip(struct_cat["pdb_id"].str.upper(), struct_cat["local_path"]))
    
    clean_sub = pd.DataFrame({
        "mutation_id": clean_pool["mutation_id"],
        "pdb_id": clean_pool["pdb_id"].str.upper(),
        "chain_id": clean_pool["chain_id"],
        "mutation_type": clean_pool["mutation_type"],
        "wildtype": clean_pool["wt_entity"],
        "mutation_pos": clean_pool["pos"],
        "mutant": clean_pool["mut_entity"],
        "is_benchmark": False
    })
    
    bench_df = pd.read_csv("data/processed/mutation_structure_mapping_v2.csv")
    bench_sub = pd.DataFrame({
        "mutation_id": [f"BENCH_{r['PDB'].strip().upper()}_{r['Dataset_Chain'].strip()}_{r['Dataset_WT'].strip()}{int(r['Position'])}{r['Dataset_Mutant'].strip()}" for _, r in bench_df.iterrows()],
        "pdb_id": bench_df["PDB"].str.strip().str.upper(),
        "chain_id": bench_df["Dataset_Chain"].str.strip(),
        "mutation_type": "protein_single_point",
        "wildtype": bench_df["Dataset_WT"].str.strip(),
        "mutation_pos": bench_df["Position"].astype(int),
        "mutant": bench_df["Dataset_Mutant"].str.strip(),
        "is_benchmark": True
    })
    
    combined = pd.concat([clean_sub, bench_sub], ignore_index=True).drop_duplicates(subset=["mutation_id"])
    
    parser = PDBParser(QUIET=True)
    results = []
    
    # Cache parsed structures for speed
    parsed_structures = {}
    
    dna_resnames = {"A", "C", "G", "T", "DA", "DC", "DG", "DT"}
    
    print(f"Processing topology for {len(combined)} mutations...")
    for idx, row in combined.iterrows():
        mid = row["mutation_id"]
        pdb = str(row["pdb_id"]).upper()
        chain = str(row["chain_id"])
        pos = int(row["mutation_pos"])
        mtype = str(row["mutation_type"])
        lpath = pdb_path_map.get(pdb, None)
        
        # Defaults
        deg_cen = 0.0
        clust_coef = 0.0
        dist_to_interface = 99.0
        interface_class = "non_interface"
        b_factor_zscore = 0.0
        local_coordination_num = 0
        interface_contact_density = 0.0
        
        if lpath and os.path.exists(lpath) and lpath != "UNAVAILABLE":
            if pdb not in parsed_structures:
                try:
                    s = parser.get_structure(pdb, lpath)
                    parsed_structures[pdb] = s
                except Exception:
                    parsed_structures[pdb] = None
            
            struct = parsed_structures.get(pdb)
            if struct is not None:
                try:
                    model = struct[0]
                    # Separate protein and DNA atoms
                    prot_atoms = []
                    dna_atoms = []
                    target_res_atoms = []
                    all_b_factors = []
                    
                    for ch in model:
                        for res in ch:
                            rname = res.get_resname().strip().upper()
                            is_dna = rname in dna_resnames
                            for atom in res:
                                all_b_factors.append(atom.get_bfactor())
                                if is_dna:
                                    dna_atoms.append(atom)
                                else:
                                    prot_atoms.append(atom)
                                if ch.id.strip().upper() == chain.strip().upper() and res.id[1] == pos:
                                    target_res_atoms.append(atom)
                                    
                    if target_res_atoms:
                        target_coords = np.array([a.get_coord() for a in target_res_atoms])
                        target_center = target_coords.mean(axis=0)
                        
                        # Distance to interface
                        other_atoms = dna_atoms if "protein" in mtype.lower() else prot_atoms
                        if other_atoms:
                            other_coords = np.array([a.get_coord() for a in other_atoms])
                            dists = np.linalg.norm(other_coords - target_center, axis=1)
                            dist_to_interface = float(np.min(dists))
                            interface_contact_density = float(np.sum(dists < 6.0))
                            
                            if dist_to_interface < 4.5:
                                interface_class = "core"
                            elif dist_to_interface < 8.0:
                                interface_class = "rim"
                            else:
                                interface_class = "non_interface"
                        
                        # B-factor zscore
                        res_b = np.mean([a.get_bfactor() for a in target_res_atoms])
                        if all_b_factors:
                            mean_b = np.mean(all_b_factors)
                            std_b = np.std(all_b_factors) + 1e-6
                            b_factor_zscore = float((res_b - mean_b) / std_b)
                            
                        # Build local contact graph (within 10 A of target center)
                        same_type_atoms = prot_atoms if "protein" in mtype.lower() else dna_atoms
                        local_atoms = [a for a in same_type_atoms if np.linalg.norm(a.get_coord() - target_center) < 10.0]
                        
                        # Residue-level local graph
                        local_res = set(a.get_parent() for a in local_atoms)
                        G = nx.Graph()
                        for r in local_res:
                            G.add_node(f"{r.get_parent().id.strip().upper()}_{r.id[1]}")
                        
                        res_list = list(local_res)
                        for i in range(len(res_list)):
                            for j in range(i + 1, len(res_list)):
                                r1, r2 = res_list[i], res_list[j]
                                coords1 = np.array([a.get_coord() for a in r1])
                                coords2 = np.array([a.get_coord() for a in r2])
                                diff = coords1[:, np.newaxis, :] - coords2[np.newaxis, :, :]
                                min_d = np.min(np.sqrt(np.sum(diff**2, axis=-1)))
                                if min_d < 5.0:
                                    G.add_edge(f"{r1.get_parent().id.strip().upper()}_{r1.id[1]}", f"{r2.get_parent().id.strip().upper()}_{r2.id[1]}")
                                    
                        target_key = f"{chain.strip().upper()}_{pos}"
                        if target_key in G:
                            local_coordination_num = G.degree(target_key)
                            deg_cen = float(local_coordination_num / max(1, len(G.nodes) - 1))
                            clust_coef = float(nx.clustering(G, target_key))
                except Exception as e:
                    pass
                    
        results.append({
            "mutation_id": mid,
            "pdb_id": pdb,
            "topo_degree_centrality": deg_cen,
            "topo_clustering_coefficient": clust_coef,
            "topo_local_coordination_num": local_coordination_num,
            "topo_dist_to_interface_A": dist_to_interface,
            "topo_interface_contact_density": interface_contact_density,
            "topo_interface_class": interface_class,
            "topo_is_core": 1 if interface_class == "core" else 0,
            "topo_is_rim": 1 if interface_class == "rim" else 0,
            "topo_is_non_interface": 1 if interface_class == "non_interface" else 0,
            "topo_b_factor_zscore": b_factor_zscore,
            "is_benchmark": row["is_benchmark"]
        })
        
    df_topo = pd.DataFrame(results)
    out_parquet = f"{out_dir}/mutation_topology_features.parquet"
    out_csv = f"{out_dir}/mutation_topology_features.csv"
    df_topo.to_parquet(out_parquet, index=False)
    df_topo.to_csv(out_csv, index=False)
    print(f"Computed topology features saved to {out_parquet} ({len(df_topo)} rows, {df_topo.shape[1]} columns)")
    return df_topo

if __name__ == "__main__":
    compute_topology()
