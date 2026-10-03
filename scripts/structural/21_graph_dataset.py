"""
21_graph_dataset.py
Constructs WT-Only 3D Residue/Nucleotide Interaction Graphs (Specification Sections 9 & 31)
Nodes: Protein residues and DNA nucleotides with invariant physical features.
Edges: Protein-DNA contacts, residue-residue proximity, nucleotide-nucleotide proximity.
Outputs:
- data/structural/graph_nodes.parquet
- data/structural/graph_edges.parquet
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch

AA3 = {'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4, 'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
       'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14, 'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19}
DNA3 = {'DA': 20, 'DC': 21, 'DG': 22, 'DT': 23, 'A': 20, 'C': 21, 'G': 22, 'T': 23}

def extract_wt_graph(pdb_id, pdb_path):
    parser = PDBParser(QUIET=True)
    try:
        s = parser.get_structure(pdb_id, pdb_path)
    except:
        return [], []

    nodes = []
    edges = []
    res_atoms = {}
    res_centers = {}

    for model in s:
        for chain in model:
            cid = chain.id
            for res in chain:
                if res.id[0] != ' ':
                    continue
                rnum = res.id[1]
                rname = res.resname.strip().upper()
                is_prot = rname in AA3
                is_dna = rname in DNA3
                if not (is_prot or is_dna):
                    continue

                atoms = list(res.get_atoms())
                if not atoms:
                    continue
                coords = np.array([a.coord for a in atoms])
                center = np.mean(coords, axis=0)
                ca_atom = next((a for a in atoms if a.name.strip() in ['CA', 'P']), atoms[0])

                node_id = f"{pdb_id}_{cid}_{rnum}"
                nodes.append({
                    'pdb_id': pdb_id,
                    'node_id': node_id,
                    'chain_id': cid,
                    'res_num': rnum,
                    'res_name': rname,
                    'is_protein': 1 if is_prot else 0,
                    'is_dna': 1 if is_dna else 0,
                    'type_id': AA3.get(rname, DNA3.get(rname, 24)),
                    'coord_x': float(ca_atom.coord[0]),
                    'coord_y': float(ca_atom.coord[1]),
                    'coord_z': float(ca_atom.coord[2]),
                    'b_factor': float(ca_atom.bfactor),
                    'atom_count': len(atoms)
                })
                res_atoms[node_id] = atoms
                res_centers[node_id] = center
        break

    # Construct spatial edges (cutoff = 7.0 A between residue centers)
    node_list = list(res_centers.keys())
    for i in range(len(node_list)):
        u = node_list[i]
        c_u = res_centers[u]
        is_p_u = nodes[i]['is_protein']
        for j in range(i + 1, len(node_list)):
            v = node_list[j]
            c_v = res_centers[v]
            d = float(np.linalg.norm(c_u - c_v))
            if d <= 7.0:
                is_p_v = nodes[j]['is_protein']
                edge_type = 'protein_protein' if (is_p_u and is_p_v) else ('dna_dna' if (not is_p_u and not is_p_v) else 'protein_dna')
                edges.append({
                    'pdb_id': pdb_id,
                    'source': u,
                    'target': v,
                    'distance': d,
                    'edge_type': edge_type
                })
    return nodes, edges

def main():
    print("=" * 70)
    print("STAGE 3 - SCRIPT 21: WT 3D INTERACTION GRAPH DATASET")
    print("=" * 70)

    master_path = Path("data/structural/structural_ml_master.parquet")
    inv_path = Path("data/structural/structure_inventory.parquet")
    df = pd.read_parquet(master_path)
    df_inv = pd.read_parquet(inv_path)

    wt_path_map = {r['wt_pdb'].upper(): r['wt_path'] for _, r in df_inv.iterrows() if r['wt_path']}
    unique_wt_pdbs = df['wt_pdb'].str.upper().unique()

    print(f"Building WT 3D graphs for {len(unique_wt_pdbs)} unique WT protein-DNA complexes...")

    all_nodes = []
    all_edges = []

    for idx, pdb_id in enumerate(unique_wt_pdbs):
        p_path = wt_path_map.get(pdb_id, None)
        if p_path and os.path.exists(p_path):
            n, e = extract_wt_graph(pdb_id, p_path)
            all_nodes.extend(n)
            all_edges.extend(e)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(unique_wt_pdbs):
            print(f"  Processed {idx + 1}/{len(unique_wt_pdbs)} complexes ({len(all_nodes)} nodes, {len(all_edges)} edges)...")

    df_nodes = pd.DataFrame(all_nodes)
    df_edges = pd.DataFrame(all_edges)

    out_dir = Path("data/structural")
    nodes_file = out_dir / "graph_nodes.parquet"
    edges_file = out_dir / "graph_edges.parquet"

    df_nodes.to_parquet(nodes_file, index=False)
    df_edges.to_parquet(edges_file, index=False)

    print(f"\n[SAVED] Graph nodes ({len(df_nodes)}) saved to {nodes_file}")
    print(f"[SAVED] Graph edges ({len(df_edges)}) saved to {edges_file}")

if __name__ == "__main__":
    main()
