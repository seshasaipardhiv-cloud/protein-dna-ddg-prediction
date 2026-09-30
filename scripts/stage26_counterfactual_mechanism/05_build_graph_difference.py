"""
Stage 26 - Step 05: Build Graph Difference Representation
=========================================================
Applies the Graph Difference Operator:
  Delta G = G_MUT - G_WT
Classifies interaction changes across 7 relations:
  - CREATED
  - DESTROYED
  - STRENGTHENED
  - WEAKENED
  - GEOMETRICALLY_SHIFTED
  - CHEMICALLY_CHANGED
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.local_interaction_graph import GraphDifferenceOperator

def build_graph_difference():
    print("=" * 80)
    print("STAGE 26 - STEP 05: BUILD GRAPH DIFFERENCE REPRESENTATION")
    print("=" * 80)

    wt_data = np.load("data/stage26/local_wt_graphs.npz")
    mut_data = np.load("data/stage26/local_mut_graphs.npz")

    diff_op = GraphDifferenceOperator()

    diffs_train = diff_op.compute_graph_differences(
        wt_data['wt_nodes_train'],
        mut_data['mut_nodes_train'],
        wt_data['rel_edges_wt_train'],
        mut_data['rel_edges_mut_train']
    )

    diffs_bench = diff_op.compute_graph_differences(
        wt_data['wt_nodes_bench'],
        mut_data['mut_nodes_bench'],
        wt_data['rel_edges_wt_bench'],
        mut_data['rel_edges_mut_bench']
    )

    out_file = "data/stage26/graph_differences.npz"
    np.savez_compressed(
        out_file,
        delta_nodes_train=diffs_train['delta_nodes'],
        delta_edges_train=diffs_train['delta_edges'],
        created_train=diffs_train['created_edges'],
        destroyed_train=diffs_train['destroyed_edges'],
        strengthened_train=diffs_train['strengthened_edges'],
        weakened_train=diffs_train['weakened_edges'],
        geom_shift_train=diffs_train['geom_shift'],
        chem_change_train=diffs_train['chem_change'],

        delta_nodes_bench=diffs_bench['delta_nodes'],
        delta_edges_bench=diffs_bench['delta_edges'],
        created_bench=diffs_bench['created_edges'],
        destroyed_bench=diffs_bench['destroyed_edges'],
        strengthened_bench=diffs_bench['strengthened_edges'],
        weakened_bench=diffs_bench['weakened_edges'],
        geom_shift_bench=diffs_bench['geom_shift'],
        chem_change_bench=diffs_bench['chem_change']
    )

    print(f"Saved graph differences to {out_file}:")
    print(f"  Train: created={np.sum(diffs_train['created_edges'] > 0):.0f} events, destroyed={np.sum(diffs_train['destroyed_edges'] > 0):.0f} events")
    print(f"  Bench: created={np.sum(diffs_bench['created_edges'] > 0):.0f} events, destroyed={np.sum(diffs_bench['destroyed_edges'] > 0):.0f} events")
    print("Step 05 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_graph_difference()
