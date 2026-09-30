"""
Phase 4: Extract Multi-Scale Graph Embeddings from Relaxed Mutant Structures.

Constructs dual molecular graphs (WT vs Relaxed Mutant) across four concentric radii:
  r in {5.0, 10.0, 15.0, 20.0} A
Encodes equivariant structural differences using the shared-weight Siamese EGNN:
  z_delta^(r) = z_mut_relaxed^(r) - z_wt^(r)
Saves embeddings to results/final_benchmark/multiscale_graph_embeddings_relaxed.npz.
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
from Bio.PDB import PDBParser

sys.stdout.reconfigure(line_buffering=True)

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.egnn import ProteinDNAEGNN
from src.preprocessing.sidechain_modeler import DNA_RESIDUES, VDW_RADII
from src.preprocessing.sidechain_refinement import get_atom_charge
from src.preprocessing.graph_builder import build_atom_graph

def parse_pdb_to_atom_list(pdb_path, target_chain, target_resseq):
    """
    High-speed direct PDB line parser into atom dicts.
    """
    atoms = []
    with open(pdb_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('ATOM  ') or line.startswith('HETATM'):
                aname = line[12:16].strip().upper()
                r_name = line[17:20].strip().upper()
                c_id = line[21]
                try:
                    r_seq = int(line[22:26].strip())
                    x = float(line[30:38])
                    y = float(line[38:46])
                    z = float(line[46:54])
                except ValueError:
                    continue
                elem = line[76:78].strip().upper() if len(line) >= 78 else (aname[0] if aname else 'C')
                if not elem:
                    elem = aname[0] if aname else 'C'
                if elem == 'H':
                    continue

                is_dna = (r_name in DNA_RESIDUES) or (len(r_name) == 1 and r_name in 'ACGT') or r_name.startswith('D')
                is_target = (c_id == target_chain and str(r_seq) == str(target_resseq))
                vdw = VDW_RADII.get(elem, 1.70)
                chg = get_atom_charge(r_name, aname, is_dna)

                atoms.append({
                    'element': elem,
                    'is_dna': is_dna,
                    'is_target': is_target,
                    'coord': np.array([x, y, z], dtype=np.float32),
                    'charge': chg,
                    'vdw': vdw,
                    'name': aname
                })
    return atoms

def extract_subgraph_from_atom_list(atoms, r_cutoff, max_distance=5.0):
    """
    Filters atoms within r_cutoff of target CA and builds atom graph.
    """
    target_cas = [a['coord'] for a in atoms if a['is_target'] and a['name'] == 'CA']
    if len(target_cas) > 0:
        center = target_cas[0]
    else:
        target_pts = [a['coord'] for a in atoms if a['is_target']]
        center = np.mean(target_pts, axis=0) if len(target_pts) > 0 else np.mean([a['coord'] for a in atoms], axis=0)

    # Compute distances to center
    dists = [float(np.linalg.norm(a['coord'] - center)) for a in atoms]
    filtered_pairs = [(a, d) for a, d in zip(atoms, dists) if d <= r_cutoff]
    if not filtered_pairs:
        filtered_pairs = list(zip(atoms, dists))

    # Cap to nearest 250 atoms to ensure fast equivariant message passing and prevent OOM
    if len(filtered_pairs) > 250:
        filtered_pairs.sort(key=lambda p: p[1])
        filtered_pairs = filtered_pairs[:250]

    filtered_atoms = [p[0] for p in filtered_pairs]
    return build_atom_graph(filtered_atoms, max_distance=max_distance)

def extract_all_relaxed_graph_embeddings():
    print("================================================================================")
    print("PHASE 4: EXTRACTING MULTI-SCALE RELAXED 3D GRAPH EMBEDDINGS (5A, 10A, 15A, 20A)")
    print("================================================================================")

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    wt_dir = "data/processed/structures/wt"
    rel_dir = "data/processed/structures/relaxed_mutant"
    out_npz = "results/final_benchmark/multiscale_graph_embeddings_relaxed.npz"

    df_map = pd.read_csv(mapping_csv)
    entry_ids = df_map['Entry_ID'].tolist()
    n_total = len(entry_ids)
    print(f"Total mutations: {n_total}")

    model = ProteinDNAEGNN(in_node_dim=10, edge_dim=2, hidden_dim=64, num_layers=3, embedding_dim=64)
    model.eval()

    all_z_delta_5A = []
    all_z_delta_10A = []
    all_z_delta_15A = []
    all_z_delta_20A = []
    all_z_absdelta_10A = []
    all_z_wt_10A = []
    all_z_mut_10A = []

    with torch.no_grad():
        for idx, row in df_map.iterrows():
            eid = row['Entry_ID']
            chain = row['PDB_Chain']
            resseq = row['PDB_Residue_Number']

            wt_pdb = os.path.join(wt_dir, f"{eid}_wt.pdb")
            rel_pdb = os.path.join(rel_dir, f"{eid}_relaxed_mut.pdb")

            if not os.path.exists(wt_pdb) or not os.path.exists(rel_pdb):
                # Fallback zeros
                all_z_delta_5A.append(np.zeros(64, dtype=np.float32))
                all_z_delta_10A.append(np.zeros(64, dtype=np.float32))
                all_z_delta_15A.append(np.zeros(64, dtype=np.float32))
                all_z_delta_20A.append(np.zeros(64, dtype=np.float32))
                all_z_absdelta_10A.append(np.zeros(64, dtype=np.float32))
                all_z_wt_10A.append(np.zeros(64, dtype=np.float32))
                all_z_mut_10A.append(np.zeros(64, dtype=np.float32))
                continue

            wt_atoms = parse_pdb_to_atom_list(wt_pdb, chain, resseq)
            rel_atoms = parse_pdb_to_atom_list(rel_pdb, chain, resseq)

            # 5A
            g_wt_5 = extract_subgraph_from_atom_list(wt_atoms, 5.0)
            g_rel_5 = extract_subgraph_from_atom_list(rel_atoms, 5.0)
            z_wt_5 = model.encode_graph(g_wt_5).numpy().squeeze(0)
            z_rel_5 = model.encode_graph(g_rel_5).numpy().squeeze(0)
            all_z_delta_5A.append(z_rel_5 - z_wt_5)

            # 10A
            g_wt_10 = extract_subgraph_from_atom_list(wt_atoms, 10.0)
            g_rel_10 = extract_subgraph_from_atom_list(rel_atoms, 10.0)
            z_wt_10 = model.encode_graph(g_wt_10).numpy().squeeze(0)
            z_rel_10 = model.encode_graph(g_rel_10).numpy().squeeze(0)
            z_d10 = z_rel_10 - z_wt_10
            all_z_delta_10A.append(z_d10)
            all_z_absdelta_10A.append(np.abs(z_d10))
            all_z_wt_10A.append(z_wt_10)
            all_z_mut_10A.append(z_rel_10)

            # 15A
            g_wt_15 = extract_subgraph_from_atom_list(wt_atoms, 15.0)
            g_rel_15 = extract_subgraph_from_atom_list(rel_atoms, 15.0)
            z_wt_15 = model.encode_graph(g_wt_15).numpy().squeeze(0)
            z_rel_15 = model.encode_graph(g_rel_15).numpy().squeeze(0)
            all_z_delta_15A.append(z_rel_15 - z_wt_15)

            # 20A
            g_wt_20 = extract_subgraph_from_atom_list(wt_atoms, 20.0)
            g_rel_20 = extract_subgraph_from_atom_list(rel_atoms, 20.0)
            z_wt_20 = model.encode_graph(g_wt_20).numpy().squeeze(0)
            z_rel_20 = model.encode_graph(g_rel_20).numpy().squeeze(0)
            all_z_delta_20A.append(z_rel_20 - z_wt_20)

            if (idx + 1) % 100 == 0 or (idx + 1) == n_total:
                print(f"  Processed {idx + 1}/{n_total} relaxed 3D molecular graphs...")

    all_z_delta_5A = np.array(all_z_delta_5A, dtype=np.float32)
    all_z_delta_10A = np.array(all_z_delta_10A, dtype=np.float32)
    all_z_delta_15A = np.array(all_z_delta_15A, dtype=np.float32)
    all_z_delta_20A = np.array(all_z_delta_20A, dtype=np.float32)
    all_z_absdelta_10A = np.array(all_z_absdelta_10A, dtype=np.float32)
    all_z_wt_10A = np.array(all_z_wt_10A, dtype=np.float32)
    all_z_mut_10A = np.array(all_z_mut_10A, dtype=np.float32)

    z_multiscale = np.hstack([
        all_z_delta_5A,
        all_z_delta_10A,
        all_z_delta_15A,
        all_z_delta_20A,
        all_z_absdelta_10A,
        all_z_wt_10A,
        all_z_mut_10A
    ])

    print(f"\nRelaxed multi-scale structural embedding shape: {z_multiscale.shape} (448 dimensions)")
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez_compressed(
        out_npz,
        entry_ids=np.array(entry_ids),
        z_delta_5A=all_z_delta_5A,
        z_delta_10A=all_z_delta_10A,
        z_delta_15A=all_z_delta_15A,
        z_delta_20A=all_z_delta_20A,
        z_absdelta_10A=all_z_absdelta_10A,
        z_wt_10A=all_z_wt_10A,
        z_mut_10A=all_z_mut_10A,
        z_multiscale=z_multiscale
    )
    print(f"[SAVED] {out_npz}")
    print("Multi-scale relaxed graph extraction completed successfully!\n")

if __name__ == '__main__':
    extract_all_relaxed_graph_embeddings()
