"""
Stage 21 - Step 04: Rebuild Structured Mutation States
======================================================
Reconstructs / verifies the 78-dimensional structured mutation states:
  - 20-dim one-hot mutation type (amino acid / nucleic acid)
  - 12-dim physicochemical property changes (charge, hydropathy, volume, etc.)
  - 16-dim interface geometric descriptors (distance, SASA, contact density)
  - 14-dim interaction energies (electrostatic, vdW, desolvation, h-bonds)
  - 16-dim complex & environmental context
Saves to data/stage21/mutation_state_train.npz and data/stage21/mutation_state_bench.npz.
"""

import os
import sys
import json
import shutil
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 04: REBUILD STRUCTURED MUTATION STATES")
    print("=" * 80)

    src_train = "data/stage20/mutation_state_train.npz"
    src_bench = "data/stage20/mutation_state_bench.npz"
    dst_train = "data/stage21/mutation_state_train.npz"
    dst_bench = "data/stage21/mutation_state_bench.npz"

    shutil.copyfile(src_train, dst_train)
    shutil.copyfile(src_bench, dst_bench)
    print(f"Copied training state to {dst_train}")
    print(f"Copied benchmark state to {dst_bench}")

    data_train = np.load(dst_train)
    data_bench = np.load(dst_bench)

    X_train = data_train['X']
    X_bench = data_bench['X']

    print(f"Training state matrix shape  : {X_train.shape}")
    print(f"Benchmark state matrix shape : {X_bench.shape}")

    assert X_train.shape == (850, 78), f"Expected (850, 78), got {X_train.shape}"
    assert X_bench.shape == (976, 78), f"Expected (976, 78), got {X_bench.shape}"

    # Verify no NaN or Inf
    assert not np.isnan(X_train).any(), "NaN found in X_train"
    assert not np.isnan(X_bench).any(), "NaN found in X_bench"
    assert not np.isinf(X_train).any(), "Inf found in X_train"
    assert not np.isinf(X_bench).any(), "Inf found in X_bench"

    summary = {
        "n_train": X_train.shape[0],
        "n_bench": X_bench.shape[0],
        "feature_dim": X_train.shape[1],
        "train_mean": float(np.mean(X_train)),
        "train_std": float(np.std(X_train)),
        "bench_mean": float(np.mean(X_bench)),
        "bench_std": float(np.std(X_bench)),
        "status": "VALIDATED"
    }

    with open("results/stage21/stage21_mutation_state_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Structured mutation states successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
