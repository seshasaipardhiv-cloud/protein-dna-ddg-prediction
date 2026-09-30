"""
Stage 2 - Step 5: Multi-Scale WT and Delta-Structure Graph Representation Engine
Builds atomic graphs across concentric spatial scales (5A, 10A, 15A, 20A) for WT and relaxed mutant structures.
Encodes invariant/equivariant geometric representations using ProteinDNAEGNN:
  - z_wt_10A (64-dim)
  - z_mut_10A (64-dim)
  - z_delta_5A (64-dim)
  - z_delta_10A (64-dim)
  - z_delta_15A (64-dim)
  - z_delta_20A (64-dim)
  - z_absdelta_10A (64-dim)
  - z_multiscale (448-dim)

Saves:
  - data/stage2_features/multiscale_graphs_train.npz
  - data/stage2_features/multiscale_graphs_benchmark.npz
"""

import os
import sys
import numpy as np
import pandas as pd
import torch

sys.stdout.reconfigure(line_buffering=True)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.egnn import ProteinDNAEGNN
from src.preprocessing.extract_relaxed_multiscale_embeddings import (
    parse_pdb_to_atom_list, extract_subgraph_from_atom_list
)

def extract_expanded_graphs():
    print("================================================================================")
    print("STAGE 2 - STEP 5: MULTI-SCALE ATOMIC GRAPH EXTRACTION (5A, 10A, 15A, 20A)")
    print("================================================================================")

    torch.manual_seed(42)
    np.random.seed(42)
    model = ProteinDNAEGNN(in_node_dim=10, edge_dim=2, hidden_dim=64, num_layers=3, embedding_dim=64)
    model.eval()

    # 1. Expanded Training Pool
    train_csv = "data/expanded/expanded_train_pool.csv"
    wt_dir = "data/processed/structures_expanded/wt"
    rel_dir = "data/processed/structures_expanded/relaxed_mutant"
    out_train_npz = "data/stage2_features/multiscale_graphs_train.npz"

    df_train = pd.read_csv(train_csv)
    n_train = len(df_train)
    print(f"Extracting multi-scale graphs for expanded training pool ({n_train} mutations)...")

    z_delta_5A_list = []
    z_delta_10A_list = []
    z_delta_15A_list = []
    z_delta_20A_list = []
    z_absdelta_10A_list = []
    z_wt_10A_list = []
    z_mut_10A_list = []
    canon_keys = []

    with torch.no_grad():
        for idx, row in df_train.iterrows():
            ckey = row['canon_key']
            canon_keys.append(ckey)
            chain = str(row['protein_chain'])
            resnum = str(row['residue_position'])

            wt_pdb = os.path.join(wt_dir, f"{ckey}_wt.pdb")
            rel_pdb = os.path.join(rel_dir, f"{ckey}_relaxed_mut.pdb")

            if not os.path.exists(wt_pdb) or not os.path.exists(rel_pdb):
                z_delta_5A_list.append(np.zeros(64, dtype=np.float32))
                z_delta_10A_list.append(np.zeros(64, dtype=np.float32))
                z_delta_15A_list.append(np.zeros(64, dtype=np.float32))
                z_delta_20A_list.append(np.zeros(64, dtype=np.float32))
                z_absdelta_10A_list.append(np.zeros(64, dtype=np.float32))
                z_wt_10A_list.append(np.zeros(64, dtype=np.float32))
                z_mut_10A_list.append(np.zeros(64, dtype=np.float32))
                continue

            wt_atoms = parse_pdb_to_atom_list(wt_pdb, chain, resnum)
            rel_atoms = parse_pdb_to_atom_list(rel_pdb, chain, resnum)

            # 5A
            g_wt_5 = extract_subgraph_from_atom_list(wt_atoms, 5.0)
            g_rel_5 = extract_subgraph_from_atom_list(rel_atoms, 5.0)
            z_wt_5 = model.encode_graph(g_wt_5).numpy().squeeze(0)
            z_rel_5 = model.encode_graph(g_rel_5).numpy().squeeze(0)
            z_delta_5A_list.append(z_rel_5 - z_wt_5)

            # 10A
            g_wt_10 = extract_subgraph_from_atom_list(wt_atoms, 10.0)
            g_rel_10 = extract_subgraph_from_atom_list(rel_atoms, 10.0)
            z_wt_10 = model.encode_graph(g_wt_10).numpy().squeeze(0)
            z_rel_10 = model.encode_graph(g_rel_10).numpy().squeeze(0)
            z_d10 = z_rel_10 - z_wt_10
            z_delta_10A_list.append(z_d10)
            z_absdelta_10A_list.append(np.abs(z_d10))
            z_wt_10A_list.append(z_wt_10)
            z_mut_10A_list.append(z_rel_10)

            # 15A
            g_wt_15 = extract_subgraph_from_atom_list(wt_atoms, 15.0)
            g_rel_15 = extract_subgraph_from_atom_list(rel_atoms, 15.0)
            z_wt_15 = model.encode_graph(g_wt_15).numpy().squeeze(0)
            z_rel_15 = model.encode_graph(g_rel_15).numpy().squeeze(0)
            z_delta_15A_list.append(z_rel_15 - z_wt_15)

            # 20A
            g_wt_20 = extract_subgraph_from_atom_list(wt_atoms, 20.0)
            g_rel_20 = extract_subgraph_from_atom_list(rel_atoms, 20.0)
            z_wt_20 = model.encode_graph(g_wt_20).numpy().squeeze(0)
            z_rel_20 = model.encode_graph(g_rel_20).numpy().squeeze(0)
            z_delta_20A_list.append(z_rel_20 - z_wt_20)

            if (idx + 1) % 200 == 0 or (idx + 1) == n_train:
                print(f"  Processed {idx + 1}/{n_train} training graphs...")

    z_delta_5A = np.array(z_delta_5A_list, dtype=np.float32)
    z_delta_10A = np.array(z_delta_10A_list, dtype=np.float32)
    z_delta_15A = np.array(z_delta_15A_list, dtype=np.float32)
    z_delta_20A = np.array(z_delta_20A_list, dtype=np.float32)
    z_absdelta_10A = np.array(z_absdelta_10A_list, dtype=np.float32)
    z_wt_10A = np.array(z_wt_10A_list, dtype=np.float32)
    z_mut_10A = np.array(z_mut_10A_list, dtype=np.float32)
    z_multiscale = np.concatenate([
        z_delta_5A, z_delta_10A, z_delta_15A, z_delta_20A,
        z_absdelta_10A, z_wt_10A, z_mut_10A
    ], axis=-1)

    np.savez_compressed(
        out_train_npz,
        canon_keys=np.array(canon_keys),
        z_delta_5A=z_delta_5A,
        z_delta_10A=z_delta_10A,
        z_delta_15A=z_delta_15A,
        z_delta_20A=z_delta_20A,
        z_absdelta_10A=z_absdelta_10A,
        z_wt_10A=z_wt_10A,
        z_mut_10A=z_mut_10A,
        z_multiscale=z_multiscale
    )
    print(f"[SAVED] Expanded training graphs ({len(canon_keys)}) saved to: {out_train_npz}")

    # 2. Frozen Benchmark
    # Map pre-existing benchmark embeddings to canonical keys
    bench_npz_src = "results/final_benchmark/multiscale_graph_embeddings_relaxed.npz"
    bench_map_csv = "data/processed/mutation_structure_mapping_v2.csv"
    out_bench_npz = "data/stage2_features/multiscale_graphs_benchmark.npz"

    df_bm = pd.read_csv(bench_map_csv)
    df_bm['canon_key'] = (
        df_bm['PDB'].str.upper() + '_' +
        df_bm['PDB_Chain'].astype(str) + '_' +
        df_bm['PDB_Residue_Number'].astype(str) + '_' +
        df_bm['Dataset_WT'] + '_' +
        df_bm['Dataset_Mutant']
    )
    eid_to_ckey = dict(zip(df_bm['Entry_ID'], df_bm['canon_key']))

    bench_src = np.load(bench_npz_src)
    bm_eids = bench_src['entry_ids'].tolist()
    bm_ckeys = [eid_to_ckey.get(eid, eid) for eid in bm_eids]

    np.savez_compressed(
        out_bench_npz,
        canon_keys=np.array(bm_ckeys),
        entry_ids=bench_src['entry_ids'],
        z_delta_5A=bench_src['z_delta_5A'],
        z_delta_10A=bench_src['z_delta_10A'],
        z_delta_15A=bench_src['z_delta_15A'],
        z_delta_20A=bench_src['z_delta_20A'],
        z_absdelta_10A=bench_src['z_absdelta_10A'],
        z_wt_10A=bench_src['z_wt_10A'],
        z_mut_10A=bench_src['z_mut_10A'],
        z_multiscale=bench_src['z_multiscale']
    )
    print(f"[SAVED] Frozen benchmark graphs ({len(bm_ckeys)}) saved to: {out_bench_npz}")

if __name__ == '__main__':
    extract_expanded_graphs()
