"""
Stage 26 - Step 03: Build Local WT Interaction Graphs
=====================================================
Constructs local WT interaction graph representations G_WT for all training
and benchmark mutations.
Nodes: 16-dim physicochemical properties (charge, volume, polarity, donors, acceptors, etc.)
Edges: 7-dim relational interaction profiles (backbone, intra-protein, protein-dna, hbond,
       salt bridge, aromatic stacking, spatial proximity).
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.local_interaction_graph import LocalInteractionGraphBuilder

def build_local_wt_graphs():
    print("=" * 80)
    print("STAGE 26 - STEP 03: BUILD LOCAL WT INTERACTION GRAPHS")
    print("=" * 80)

    os.makedirs("data/stage26", exist_ok=True)

    # 1. Load manifests
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 2. Load Stage 19 underlying graph nodes & relational edges
    g_train = np.load("data/stage19/wt_mut_graphs_train.npz")
    g_bench = np.load("data/stage19/wt_mut_graphs_bench.npz")

    builder = LocalInteractionGraphBuilder(radius_angstrom=6.0)

    # Verify and construct WT graph representations
    wt_train = builder.build_graph_representations(
        df_train,
        g_train['wt_nodes'],
        g_train['mut_nodes'],
        g_train['rel_edges_wt'],
        g_train['rel_edges_mut']
    )
    wt_bench = builder.build_graph_representations(
        df_bench,
        g_bench['wt_nodes'],
        g_bench['mut_nodes'],
        g_bench['rel_edges_wt'],
        g_bench['rel_edges_mut']
    )

    out_file = "data/stage26/local_wt_graphs.npz"
    np.savez_compressed(
        out_file,
        wt_nodes_train=wt_train['wt_nodes'],
        rel_edges_wt_train=wt_train['rel_edges_wt'],
        wt_nodes_bench=wt_bench['wt_nodes'],
        rel_edges_wt_bench=wt_bench['rel_edges_wt']
    )

    print(f"Saved local WT interaction graphs to {out_file}:")
    print(f"  Train: wt_nodes={wt_train['wt_nodes'].shape}, rel_edges={wt_train['rel_edges_wt'].shape}")
    print(f"  Bench: wt_nodes={wt_bench['wt_nodes'].shape}, rel_edges={wt_bench['rel_edges_wt'].shape}")
    print("Step 03 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_local_wt_graphs()
