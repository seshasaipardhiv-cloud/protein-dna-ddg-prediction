"""
Stage 21 - Step 02: Verify Frozen Benchmark Dataset
===================================================
Verifies the immutable zero-shot benchmark dataset:
  - Exact N = 976 single-point mutations
  - Exactly 93 unseen complexes (by pdb_id)
  - SST = 1444.0118 exactly
  - Zero overlap with training set complexes
Saves results/stage21/stage21_benchmark_verified.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 02: VERIFY FROZEN BENCHMARK DATASET")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    N_bench = len(df_bench)
    print(f"Benchmark mutation count: {N_bench}")
    assert N_bench == 976, f"Expected 976 mutations, got {N_bench}"

    # Target values and SST
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_bench.columns else (
        'target' if 'target' in df_bench.columns else 'DeltaDeltaG'
    )
    y_bench = df_bench[y_col].values.astype(np.float32)
    sst = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    print(f"Target column: {y_col}")
    print(f"Benchmark SST: {sst:.4f}")
    assert abs(sst - 1444.0118) < 0.05, f"Benchmark SST {sst:.4f} differs from 1444.0118"

    # Complex IDs
    bench_pdbs = set(df_bench['pdb_id'].dropna().unique())
    train_pdbs = set(df_train['pdb_id'].dropna().unique())
    print(f"Unique benchmark PDB IDs: {len(bench_pdbs)}")
    assert len(bench_pdbs) == 93, f"Expected 93 unique benchmark PDB IDs, got {len(bench_pdbs)}"

    # Complex separation / zero leakage
    overlap = bench_pdbs.intersection(train_pdbs)
    print(f"Overlap between benchmark and train PDB complexes: {len(overlap)}")
    assert len(overlap) == 0, f"Benchmark complex leakage detected: {overlap}"

    summary = {
        "N_bench": N_bench,
        "sst": sst,
        "n_complexes": len(bench_pdbs),
        "complex_overlap_count": len(overlap),
        "target_col": y_col,
        "is_frozen": True
    }
    with open("results/stage21/stage21_benchmark_verified.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nFrozen zero-shot benchmark verified with ZERO complex leakage.")
    print("=" * 80)

if __name__ == "__main__":
    main()
