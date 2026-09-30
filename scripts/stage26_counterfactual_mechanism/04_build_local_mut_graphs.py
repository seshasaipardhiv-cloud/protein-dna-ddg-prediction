"""
Stage 26 - Step 04: Build Local MUT Interaction Graphs
======================================================
Constructs local MUT interaction graph representations G_MUT for all training
and benchmark mutations.
Nodes: 16-dim mutant residue physicochemical descriptors.
Edges: 7-dim relational interaction profiles in the mutated local environment.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.local_interaction_graph import LocalInteractionGraphBuilder

def build_local_mut_graphs():
    print("=" * 80)
    print("STAGE 26 - STEP 04: BUILD LOCAL MUT INTERACTION GRAPHS")
    print("=" * 80)

    os.makedirs("data/stage26", exist_ok=True)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    g_train = np.load("data/stage19/wt_mut_graphs_train.npz")
    g_bench = np.load("data/stage19/wt_mut_graphs_bench.npz")

    builder = LocalInteractionGraphBuilder(radius_angstrom=6.0)

    mut_train = builder.build_graph_representations(
        df_train,
        g_train['wt_nodes'],
        g_train['mut_nodes'],
        g_train['rel_edges_wt'],
        g_train['rel_edges_mut']
    )
    mut_bench = builder.build_graph_representations(
        df_bench,
        g_bench['wt_nodes'],
        g_bench['mut_nodes'],
        g_bench['rel_edges_wt'],
        g_bench['rel_edges_mut']
    )

    out_file = "data/stage26/local_mut_graphs.npz"
    np.savez_compressed(
        out_file,
        mut_nodes_train=mut_train['mut_nodes'],
        rel_edges_mut_train=mut_train['rel_edges_mut'],
        mut_nodes_bench=mut_bench['mut_nodes'],
        rel_edges_mut_bench=mut_bench['rel_edges_mut']
    )

    print(f"Saved local MUT interaction graphs to {out_file}:")
    print(f"  Train: mut_nodes={mut_train['mut_nodes'].shape}, rel_edges={mut_train['rel_edges_mut'].shape}")
    print(f"  Bench: mut_nodes={mut_bench['mut_nodes'].shape}, rel_edges={mut_bench['rel_edges_mut'].shape}")
    print("Step 04 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_local_mut_graphs()
