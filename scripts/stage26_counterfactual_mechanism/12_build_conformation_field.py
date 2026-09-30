"""
Stage 26 - Step 12: Build Conformation & Strain Field Specialist Features
========================================================================
Builds 6-dim input features for the Conformation Specialist:
  1. Backbone covalent contact delta (relation index 0)
  2. Spatial proximity edge delta (relation index 6)
  3. Geometric spatial shift (geom_shift)
  4. Backbone / torsion strain proxy delta (E_feats index 5)
  5. Overall perturbation proxy delta (E_feats index 7)
  6. Chemical change magnitude (chem_change)
"""

import os
import numpy as np

def build_conformation_field():
    print("=" * 80)
    print("STAGE 26 - STEP 12: BUILD CONFORMATION & STRAIN FIELD SPECIALIST FEATURES")
    print("=" * 80)

    diffs = np.load("data/stage26/graph_differences.npz")
    e_tr = np.load("data/stage19/energy_features_train.npz")['E_feats']
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats']

    f_conf_train = np.column_stack([
        diffs['delta_edges_train'][:, 0],
        diffs['delta_edges_train'][:, 6],
        diffs['geom_shift_train'][:, 0],
        e_tr[:, 5],
        e_tr[:, 7],
        diffs['chem_change_train'][:, 0]
    ]).astype(np.float32)

    f_conf_bench = np.column_stack([
        diffs['delta_edges_bench'][:, 0],
        diffs['delta_edges_bench'][:, 6],
        diffs['geom_shift_bench'][:, 0],
        e_bench[:, 5],
        e_bench[:, 7],
        diffs['chem_change_bench'][:, 0]
    ]).astype(np.float32)

    out_file = "data/stage26/field_conformation.npz"
    np.savez_compressed(out_file, f_train=f_conf_train, f_bench=f_conf_bench)

    print(f"Saved conformation specialist field to {out_file}:")
    print(f"  Train: shape={f_conf_train.shape}, Bench: shape={f_conf_bench.shape}")
    print("Step 12 complete.")
    print("=" * 80)

if __name__ == '__main__':
    build_conformation_field()
