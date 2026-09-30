"""
Stage 25 - Step 02: Verify Frozen Benchmark & Strict PDB Isolation
==================================================================
Audits:
  - Benchmark dataset immutability: N=976, SST=1444.0118, 93 unique PDB complexes
  - Training dataset: N=850, 5 folds, 232 unique PDB complexes
  - Zero PDB overlap between train and benchmark
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 02: VERIFY FROZEN BENCHMARK & STRICT ISOLATION")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(bench_path), f"Missing benchmark dataset: {bench_path}"
    assert os.path.exists(train_path), f"Missing train dataset: {train_path}"

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    # 1. Benchmark checks
    assert len(df_bench) == 976, f"Expected 976 benchmark mutations, got {len(df_bench)}"
    n_bench_cpx = df_bench['pdb_id'].nunique()
    assert n_bench_cpx == 93, f"Expected 93 benchmark complexes, got {n_bench_cpx}"

    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float64)
    sst = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"SST mismatch: {sst:.4f} vs 1444.0118"

    # 2. Train checks
    assert len(df_train) == 850, f"Expected 850 train mutations, got {len(df_train)}"
    n_train_cpx = df_train['pdb_id'].nunique()
    assert n_train_cpx == 232, f"Expected 232 train complexes, got {n_train_cpx}"
    fold_counts = df_train['fold'].value_counts().to_dict()
    assert all(c == 170 for c in fold_counts.values()), f"Unbalanced folds: {fold_counts}"

    # 3. Isolation audit
    bench_pdbs = set(df_bench['pdb_id'].unique())
    train_pdbs = set(df_train['pdb_id'].unique())
    overlap = bench_pdbs.intersection(train_pdbs)
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {overlap}"

    print(f"  Benchmark mutations : {len(df_bench)}")
    print(f"  Benchmark complexes : {n_bench_cpx}")
    print(f"  Benchmark SST       : {sst:.4f}")
    print(f"  Train mutations     : {len(df_train)}")
    print(f"  Train complexes     : {n_train_cpx}")
    print(f"  PDB Overlap         : {len(overlap)} (STRICT ZERO LEAKAGE)")

    audit = {
        "benchmark_mutations": len(df_bench),
        "benchmark_complexes": n_bench_cpx,
        "benchmark_sst": sst,
        "train_mutations": len(df_train),
        "train_complexes": n_train_cpx,
        "pdb_overlap": len(overlap),
        "isolation_verified": True
    }

    with open("results/stage25/stage25_benchmark_audit.json", "w") as fp:
        json.dump(audit, fp, indent=2)

    print("\nBenchmark and PDB isolation verified successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
