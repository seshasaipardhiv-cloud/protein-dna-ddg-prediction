"""
Stage 26 - Step 08: Build Hydrogen Bond Field Specialist Features
=================================================================
Builds 6-dim input features for the Hydrogen Bond Specialist:
  1. H-bond donor delta (node index 4)
  2. H-bond acceptor delta (node index 5)
  3. H-bond edge delta (relation index 3)
  4. H-bond created event
  5. H-bond destroyed event
  6. H-bond energy proxy delta (E_feats index 2)
"""

import os
import numpy as np

def build_hbond_field():
    print("=" * 80)
    print("STAGE 26 - STEP 08: BUILD HYDROGEN BOND FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    e_tr = np.load("data/stage19/energy_features_train.npz")['E_feats']
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    f_hbond_train = np.column_stack([
        diffs['delta_nodes_train'][:, 4],
        diffs['delta_nodes_train'][:, 5],
        diffs['delta_edges_train'][:, 3],
        diffs['created_train'][:, 3],
        diffs['destroyed_train'][:, 3],
        e_tr[:, 2]
    ]).astype(np.float32)

    f_hbond_bench = np.column_stack([
        diffs['delta_nodes_bench'][:, 4],
        diffs['delta_nodes_bench'][:, 5],
        diffs['delta_edges_bench'][:, 3],
        diffs['created_bench'][:, 3],
        diffs['destroyed_bench'][:, 3],
        e_bench[:, 2]
    ]).astype(np.float32)

    out_file = "data/stage26/field_hbond.npz"
    np.savez_compressed(out_file, f_train=f_hbond_train, f_bench=f_hbond_bench)

    print(f"Saved H-bond specialist field to {out_file}:")
    print(f"  Train: shape={f_hbond_train.shape}, Bench: shape={f_hbond_bench.shape}")
    print("Step 08 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_hbond_field()
