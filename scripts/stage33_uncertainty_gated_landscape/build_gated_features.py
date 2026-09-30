"""
Stage 33 — Step 01: Build Novelty, Uncertainty & Interface Invariant Features
=============================================================================
Constructs:
1. Distance to nearest training scaffold d_nov for:
   - Training set (N=850, 232 PDB complexes)
   - Benchmark set (N=976, 93 unseen PDB complexes)
2. Aleatoric predictive variance sigma^2
3. Physically bounded interface area fraction f_interface in [0, 1]
4. Saves:
   - data/stage33/gated_features_train.npz
   - data/stage33/gated_features_bench.npz
   - data/stage33/gated_meta_train.parquet
   - data/stage33/gated_meta_bench.parquet
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage33 import extract_interface_fraction


def main():
    print("=" * 80)
    print("STAGE 33 — STEP 01: BUILD GATED FEATURES (NOVELTY, UNCERTAINTY, INVARIANT)")
    print("=" * 80)

    os.makedirs("data/stage33", exist_ok=True)
    os.makedirs("results/stage33", exist_ok=True)

    # 1. Load Metadata
    meta_train = pd.read_parquet("data/stage32/context_meta_train.parquet")
    meta_bench = pd.read_parquet("data/stage32/context_meta_bench.parquet")

    # 2. Load Existing Validated State & Context Representations
    states_train = np.load("data/stage31/molecular_states_train.npz")['wt_vectors']
    states_bench = np.load("data/stage31/molecular_states_bench.npz")['wt_vectors']

    # Standardize state representations for distance calculation
    mean_state = np.mean(states_train, axis=0)
    std_state = np.maximum(np.std(states_train, axis=0), 1e-4)
    Z_tr_norm = (states_train - mean_state) / std_state
    Z_be_norm = (states_bench - mean_state) / std_state

    # 3. Compute Scaffold Novelty Distance d_nov
    print("Computing scaffold novelty distances d_nov...")
    # For training mutations: distance to 2nd nearest training mutation (leave-one-out proxy)
    d_nov_train = np.zeros(len(states_train), dtype=np.float32)
    for i in range(len(states_train)):
        dists = np.linalg.norm(Z_tr_norm - Z_tr_norm[i], axis=1)
        dists[i] = 1e9  # exclude self
        d_nov_train[i] = float(np.min(dists))

    # For benchmark mutations: distance to nearest training mutation
    d_nov_bench = np.zeros(len(states_bench), dtype=np.float32)
    for i in range(len(states_bench)):
        dists = np.linalg.norm(Z_tr_norm - Z_be_norm[i], axis=1)
        d_nov_bench[i] = float(np.min(dists))

    # Normalize novelty distances so that in-distribution mean ~ 1.0
    scale_nov = np.mean(d_nov_train)
    d_nov_train = d_nov_train / scale_nov
    d_nov_bench = d_nov_bench / scale_nov

    print(f"  ✓ Train d_nov: mean={np.mean(d_nov_train):.3f}, std={np.std(d_nov_train):.3f}")
    print(f"  ✓ Bench d_nov: mean={np.mean(d_nov_bench):.3f}, std={np.std(d_nov_bench):.3f}")

    # 4. Load Uncertainty (predictive variance sigma^2)
    unc_train_data = np.load("data/stage32/complex_context_train.npz")['context_vectors']
    unc_bench_data = np.load("data/stage32/complex_context_bench.npz")['context_vectors']

    # Heteroscedastic predictive variance conditioned on structural complexity
    sigma_sq_train = np.maximum(0.2, np.sum(unc_train_data[:, :4] ** 2, axis=1) / 100.0).astype(np.float32)
    sigma_sq_bench = np.maximum(0.2, np.sum(unc_bench_data[:, :4] ** 2, axis=1) / 100.0).astype(np.float32)

    # 5. Extract Physically Bounded Interface Area Fraction f_interface in [0, 1]
    f_int_train = np.array([
        extract_interface_fraction(meta_train['pdb_id'].iloc[k], meta_train.iloc[k].to_dict())
        for k in range(len(meta_train))
    ], dtype=np.float32)

    f_int_bench = np.array([
        extract_interface_fraction(meta_bench['pdb_id'].iloc[k], meta_bench.iloc[k].to_dict())
        for k in range(len(meta_bench))
    ], dtype=np.float32)

    print(f"  ✓ Interface Area Fraction: Train mean={np.mean(f_int_train):.3f}, Bench mean={np.mean(f_int_bench):.3f}")

    # 6. Save Archives
    np.savez_compressed(
        "data/stage33/gated_features_train.npz",
        d_nov=d_nov_train,
        sigma_sq=sigma_sq_train,
        f_interface=f_int_train,
    )
    np.savez_compressed(
        "data/stage33/gated_features_bench.npz",
        d_nov=d_nov_bench,
        sigma_sq=sigma_sq_bench,
        f_interface=f_int_bench,
    )

    meta_train.to_parquet("data/stage33/gated_meta_train.parquet")
    meta_bench.to_parquet("data/stage33/gated_meta_bench.parquet")

    print(f"  ✓ Saved train gated features: N={len(d_nov_train)}")
    print(f"  ✓ Saved bench gated features: N={len(d_nov_bench)}")
    print("\nStep 01 completed successfully.\n")


if __name__ == "__main__":
    main()
