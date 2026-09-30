"""
Stage 22 - Step 08: Build Complex Context Features
==================================================
Extracts complex-level descriptors:
  1. Complex mutation count
  2. Log(1 + complex mutation count)
Saves data/stage22/complex_context_features.npz.
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 08: BUILD COMPLEX CONTEXT FEATURES")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # Complex mutation counts
    train_counts = df_train['pdb_id'].map(df_train['pdb_id'].value_counts()).values.astype(np.float32)
    bench_counts = df_bench['pdb_id'].map(df_bench['pdb_id'].value_counts()).values.astype(np.float32)

    C_train = np.column_stack([
        train_counts,
        np.log1p(train_counts)
    ]).astype(np.float32)

    C_bench = np.column_stack([
        bench_counts,
        np.log1p(bench_counts)
    ]).astype(np.float32)

    print(f"Train complex context features shape: {C_train.shape}")
    print(f"Bench complex context features shape: {C_bench.shape}")

    np.savez_compressed(
        "data/stage22/complex_context_features.npz",
        C_train=C_train,
        C_bench=C_bench,
        feature_names=["complex_mut_count", "log_complex_mut_count"]
    )

    print("Complex context features successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
