"""
Stage 26 - Step 01: Verify Frozen Benchmark & Strict Isolation
==============================================================
Audits:
  - Benchmark immutability: N=976, SST=1444.0118, 93 unseen complexes
  - Training dataset: N=850, 5 folds, 232 unique PDB complexes
  - Zero PDB overlap between train and benchmark
Saves results/stage26/stage26_benchmark_audit.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 26 - STEP 01: VERIFY FROZEN BENCHMARK & STRICT ISOLATION")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"

    assert os.path.exists(bench_path)
    assert os.path.exists(train_path)

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    assert len(df_bench) == 976
    n_bench_cpx = df_bench['pdb_id'].nunique()
    assert n_bench_cpx == 93

    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float64)
    sst = float(np.sum((y_bench - np.mean(y_bench)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3)

    assert len(df_train) == 850
    n_train_cpx = df_train['pdb_id'].nunique()
    assert n_train_cpx == 232

    bench_pdbs = set(df_bench['pdb_id'].unique())
    train_pdbs = set(df_train['pdb_id'].unique())
    overlap = bench_pdbs.intersection(train_pdbs)
    assert len(overlap) == 0, f"LEAKAGE DETECTED: {overlap}"

    print(f"  Benchmark mutations : {len(df_bench)}")
    print(f"  Benchmark complexes : {n_bench_cpx}")
    print(f"  Benchmark SST       : {sst:.4f}")
    print(f"  Train mutations     : {len(df_train)}")
    print(f"  Train complexes     : {n_train_cpx}")
    print(f"  PDB Overlap         : {len(overlap)} (ZERO LEAKAGE CONFIRMED)")

    audit = {
        "benchmark_mutations": len(df_bench),
        "benchmark_complexes": n_bench_cpx,
        "benchmark_sst": sst,
        "train_mutations": len(df_train),
        "train_complexes": n_train_cpx,
        "pdb_overlap": len(overlap),
        "isolation_verified": True
    }

    with open("results/stage26/stage26_benchmark_audit.json", "w") as fp:
        json.dump(audit, fp, indent=2)

    print("\nBenchmark integrity and strict isolation verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
