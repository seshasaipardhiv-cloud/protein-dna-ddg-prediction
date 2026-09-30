"""
Stage 26 - Step 11: Build Solvation & Exposure Field Specialist Features
========================================================================
Builds 6-dim input features for the Solvation Specialist:
  1. Hydropathy delta (node index 1)
  2. Polarity delta (node index 3)
  3. Protein-DNA contact delta (relation index 2, interface burial)
  4. Solvation energy proxy delta (E_feats index 3)
  5. Geometric neighborhood shift (SASA proxy)
  6. Contact density proxy delta (E_feats index 6)
"""

import os
import numpy as np

def build_solvation_field():
    print("=" * 80)
    print("STAGE 26 - STEP 11: BUILD SOLVATION & EXPOSURE FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    e_tr = np.load("data/stage19/energy_features_train.npz")['E_feats']
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    f_solv_train = np.column_stack([
        diffs['delta_nodes_train'][:, 1],
        diffs['delta_nodes_train'][:, 3],
        diffs['delta_edges_train'][:, 2],
        e_tr[:, 3],
        diffs['geom_shift_train'][:, 0],
        e_tr[:, 6]
    ]).astype(np.float32)

    f_solv_bench = np.column_stack([
        diffs['delta_nodes_bench'][:, 1],
        diffs['delta_nodes_bench'][:, 3],
        diffs['delta_edges_bench'][:, 2],
        e_bench[:, 3],
        diffs['geom_shift_bench'][:, 0],
        e_bench[:, 6]
    ]).astype(np.float32)

    out_file = "data/stage26/field_solvation.npz"
    np.savez_compressed(out_file, f_train=f_solv_train, f_bench=f_solv_bench)

    print(f"Saved solvation specialist field to {out_file}:")
    print(f"  Train: shape={f_solv_train.shape}, Bench: shape={f_solv_bench.shape}")
    print("Step 11 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_solvation_field()
