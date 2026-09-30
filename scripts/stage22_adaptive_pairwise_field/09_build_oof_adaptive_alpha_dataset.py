"""
Stage 22 - Step 09: Assemble OOF Adaptive Alpha Dataset
======================================================
Concatenates:
  1. Pairwise reliability features (6 dims)
  2. Champion uncertainty features (6 dims)
  3. Mutation context features (9 dims)
  4. Complex context features (2 dims)
Total: 23-dimensional context vector c_i.
Standardizes features using mean/std fit STRICTLY on training data.
Saves data/stage22/oof_adaptive_alpha_dataset.npz.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 09: ASSEMBLE OOF ADAPTIVE ALPHA DATASET")
    print("=" * 80)

    # 1. Load feature blocks
    f_rel = np.load("data/stage22/pairwise_reliability_features.npz")
    f_unc = np.load("data/stage22/champion_uncertainty_features.npz")
    f_mut = np.load("data/stage22/mutation_context_features.npz")
    f_cpx = np.load("data/stage22/complex_context_features.npz")

    C_train_raw = np.column_stack([
        f_rel['F_train'],
        f_unc['U_train'],
        f_mut['M_train'],
        f_cpx['C_train']
    ]).astype(np.float32)

    C_bench_raw = np.column_stack([
        f_rel['F_bench'],
        f_unc['U_bench'],
        f_mut['M_bench'],
        f_cpx['C_bench']
    ]).astype(np.float32)

    all_feature_names = (
        list(f_rel['feature_names']) +
        list(f_unc['feature_names']) +
        list(f_mut['feature_names']) +
        list(f_cpx['feature_names'])
    )

    print(f"Total raw context features: {len(all_feature_names)}")
    print(f"C_train_raw shape: {C_train_raw.shape}")
    print(f"C_bench_raw shape: {C_bench_raw.shape}")

    # 2. Standardize features strictly using training statistics
    mean_train = np.mean(C_train_raw, axis=0)
    std_train = np.std(C_train_raw, axis=0)
    std_train[std_train < 1e-6] = 1.0

    C_train = ((C_train_raw - mean_train) / std_train).astype(np.float32)
    C_bench = ((C_bench_raw - mean_train) / std_train).astype(np.float32)

    np.savez_compressed(
        "data/stage22/oof_adaptive_alpha_dataset.npz",
        C_train=C_train,
        C_bench=C_bench,
        mean_train=mean_train,
        std_train=std_train,
        feature_names=all_feature_names
    )

    print("Adaptive alpha dataset successfully standardized and assembled.")
    print("=" * 80)

if __name__ == "__main__":
    main()
