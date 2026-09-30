"""
Stage 22 - Step 04: Rebuild Pairwise State
==========================================
Prepares structured mutation state (78 dims) for training and benchmark in data/stage22/.
"""

import os
import shutil
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 04: REBUILD PAIRWISE STATE")
    print("=" * 80)

    src_train = "data/stage21/mutation_state_train.npz"
    src_bench = "data/stage21/mutation_state_bench.npz"
    dst_train = "data/stage22/mutation_state_train.npz"
    dst_bench = "data/stage22/mutation_state_bench.npz"

    shutil.copyfile(src_train, dst_train)
    shutil.copyfile(src_bench, dst_bench)

    X_train = np.load(dst_train)['X']
    X_bench = np.load(dst_bench)['X']

    assert X_train.shape == (850, 78)
    assert X_bench.shape == (976, 78)

    print(f"Mutation state train: {X_train.shape}")
    print(f"Mutation state bench: {X_bench.shape}")
    print("Pairwise state successfully rebuilt.")
    print("=" * 80)

if __name__ == "__main__":
    main()
