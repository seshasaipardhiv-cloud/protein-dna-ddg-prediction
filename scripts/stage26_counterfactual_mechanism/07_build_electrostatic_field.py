"""
Stage 26 - Step 07: Build Electrostatic Field Specialist Features
=================================================================
Builds 6-dim input features for the Electrostatic Specialist:
  1. Charge delta (node index 0)
  2. Salt bridge edge delta (relation index 4)
  3. Salt bridge created event
  4. Salt bridge destroyed event
  5. Electrostatic energy proxy delta (E_feats index 0)
  6. Net chemical charge divergence
"""

import os
import numpy as np

def build_electrostatic_field():
    print("=" * 80)
    print("STAGE 26 - STEP 07: BUILD ELECTROSTATIC FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    e_tr = np.load("data/stage19/energy_features_train.npz")['E_feats']
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    f_elec_train = np.column_stack([
        diffs['delta_nodes_train'][:, 0],
        diffs['delta_edges_train'][:, 4],
        diffs['created_train'][:, 4],
        diffs['destroyed_train'][:, 4],
        e_tr[:, 0],
        diffs['chem_change_train'][:, 0] * np.sign(diffs['delta_nodes_train'][:, 0] + 1e-6)
    ]).astype(np.float32)

    f_elec_bench = np.column_stack([
        diffs['delta_nodes_bench'][:, 0],
        diffs['delta_edges_bench'][:, 4],
        diffs['created_bench'][:, 4],
        diffs['destroyed_bench'][:, 4],
        e_bench[:, 0],
        diffs['chem_change_bench'][:, 0] * np.sign(diffs['delta_nodes_bench'][:, 0] + 1e-6)
    ]).astype(np.float32)

    out_file = "data/stage26/field_electrostatic.npz"
    np.savez_compressed(out_file, f_train=f_elec_train, f_bench=f_elec_bench)

    print(f"Saved electrostatic specialist field to {out_file}:")
    print(f"  Train: shape={f_elec_train.shape}, Bench: shape={f_elec_bench.shape}")
    print("Step 07 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_electrostatic_field()
