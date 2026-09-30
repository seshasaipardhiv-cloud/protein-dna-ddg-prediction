"""
Stage 26 - Step 10: Build Aromatic & Stacking Field Specialist Features
======================================================================
Builds 6-dim input features for the Stacking Specialist:
  1. Aromatic property delta (node index 6)
  2. Aromatic stacking edge delta (relation index 5)
  3. Stacking created event
  4. Stacking destroyed event
  5. Stacking strengthened event
  6. Stacking weakened event
"""

import os
import numpy as np

def build_stacking_field():
    print("=" * 80)
    print("STAGE 26 - STEP 10: BUILD AROMATIC & STACKING FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")

    f_stack_train = np.column_stack([
        diffs['delta_nodes_train'][:, 6],
        diffs['delta_edges_train'][:, 5],
        diffs['created_train'][:, 5],
        diffs['destroyed_train'][:, 5],
        diffs['strengthened_train'][:, 5],
        diffs['weakened_train'][:, 5]
    ]).astype(np.float32)

    f_stack_bench = np.column_stack([
        diffs['delta_nodes_bench'][:, 6],
        diffs['delta_edges_bench'][:, 5],
        diffs['created_bench'][:, 5],
        diffs['destroyed_bench'][:, 5],
        diffs['strengthened_bench'][:, 5],
        diffs['weakened_bench'][:, 5]
    ]).astype(np.float32)

    out_file = "data/stage26/field_stacking.npz"
    np.savez_compressed(out_file, f_train=f_stack_train, f_bench=f_stack_bench)

    print(f"Saved stacking specialist field to {out_file}:")
    print(f"  Train: shape={f_stack_train.shape}, Bench: shape={f_stack_bench.shape}")
    print("Step 10 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_stacking_field()
