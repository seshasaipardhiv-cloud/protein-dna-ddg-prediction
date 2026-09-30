"""
Stage 22 - Step 07: Build Mutation Context Features
===================================================
Extracts physicochemical, geometric, and novelty descriptors from the
structured mutation state:
  1. is_protein flag (index 19)
  2. charge change (index 20)
  3. hydropathy change (index 21)
  4. volume change (index 22)
  5. polarity change (index 23)
  6. aromatic change (index 24)
  7. interface distance (index 32)
  8. SASA descriptor (index 33)
  9. structural novelty score (index 76)
Saves data/stage22/mutation_context_features.npz.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 07: BUILD MUTATION CONTEXT FEATURES")
    print("=" * 80)

    state_train = np.load("data/stage22/mutation_state_train.npz")['X']
    state_bench = np.load("data/stage22/mutation_state_bench.npz")['X']

    indices = [19, 20, 21, 22, 23, 24, 32, 33, 76]
    feature_names = [
        "is_protein", "charge_change", "hydropathy_change", "volume_change",
        "polarity_change", "aromatic_change", "interface_dist", "sasa_desc", "structural_novelty"
    ]

    M_train = state_train[:, indices].astype(np.float32)
    M_bench = state_bench[:, indices].astype(np.float32)

    print(f"Train mutation context features shape: {M_train.shape}")
    print(f"Bench mutation context features shape: {M_bench.shape}")

    np.savez_compressed(
        "data/stage22/mutation_context_features.npz",
        M_train=M_train,
        M_bench=M_bench,
        feature_names=feature_names
    )

    print("Mutation context features successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
