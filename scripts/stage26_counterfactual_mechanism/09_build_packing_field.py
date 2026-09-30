"""
Stage 26 - Step 09: Build Packing & Sterics Field Specialist Features
====================================================================
Builds 6-dim input features for the Packing/Sterics Specialist:
  1. Volume delta (node index 2)
  2. Intra-protein contact delta (relation index 1)
  3. Contact created event (new packing)
  4. Contact destroyed event (cavity expansion)
  5. Van der Waals energy proxy delta (E_feats index 1)
  6. Steric clash proxy delta (E_feats index 4)
"""

import os
import numpy as np

def build_packing_field():
    print("=" * 80)
    print("STAGE 26 - STEP 09: BUILD PACKING & STERICS FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    e_tr = np.load("data/stage19/energy_features_train.npz")['E_feats']
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    f_pack_train = np.column_stack([
        diffs['delta_nodes_train'][:, 2],
        diffs['delta_edges_train'][:, 1],
        diffs['created_train'][:, 1],
        diffs['destroyed_train'][:, 1],
        e_tr[:, 1],
        e_tr[:, 4]
    ]).astype(np.float32)

    f_pack_bench = np.column_stack([
        diffs['delta_nodes_bench'][:, 2],
        diffs['delta_edges_bench'][:, 1],
        diffs['created_bench'][:, 1],
        diffs['destroyed_bench'][:, 1],
        e_bench[:, 1],
        e_bench[:, 4]
    ]).astype(np.float32)

    out_file = "data/stage26/field_packing.npz"
    np.savez_compressed(out_file, f_train=f_pack_train, f_bench=f_pack_bench)

    print(f"Saved packing specialist field to {out_file}:")
    print(f"  Train: shape={f_pack_train.shape}, Bench: shape={f_pack_bench.shape}")
    print("Step 09 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_packing_field()
