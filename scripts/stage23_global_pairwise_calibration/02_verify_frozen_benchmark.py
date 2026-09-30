"""
Stage 23 - Step 02: Verify Frozen Benchmark
===========================================
Verifies that the frozen zero-shot benchmark contract is fully preserved:
  - N = 976 single-point mutations
  - 93 unseen protein-DNA complexes
  - SST = 1444.0118
  - Exactly zero PDB overlap with 850 training mutations
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 02: VERIFY FROZEN BENCHMARK")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")

    N_bench = len(df_bench)
    N_train = len(df_train)
    assert N_bench == 976, f"Expected 976 benchmark mutations, got {N_bench}"
    assert N_train == 850, f"Expected 850 train mutations, got {N_train}"

    cpx_col = 'pdb_id' if 'pdb_id' in df_bench.columns else 'complex_id'
    bench_pdbs = set(df_bench[cpx_col].unique())
    train_pdbs = set(df_train[cpx_col].unique())
    n_cpx = len(bench_pdbs)
    assert n_cpx == 93, f"Expected 93 unseen benchmark complexes, got {n_cpx}"

    overlap = bench_pdbs.intersection(train_pdbs)
    assert len(overlap) == 0, f"Critical PDB overlap detected: {overlap}"

    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST ~ 1444.0118, got {sst}"

    print(f"Frozen Benchmark Contract:")
    print(f"  Benchmark Mutations   : {N_bench}")
    print(f"  Benchmark Complexes   : {n_cpx}")
    print(f"  Training Mutations    : {N_train}")
    print(f"  Training Complexes    : {len(train_pdbs)}")
    print(f"  Cross-Pool Overlap    : {len(overlap)} (Strict Zero Leakage)")
    print(f"  Target SST            : {sst:.4f}")

    summary = {
        "n_benchmark": N_bench,
        "n_complexes": n_cpx,
        "n_train": N_train,
        "overlap_count": len(overlap),
        "sst": sst,
        "status": "PASSED"
    }

    with open("results/stage23/frozen_benchmark_verified.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nFrozen benchmark successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
