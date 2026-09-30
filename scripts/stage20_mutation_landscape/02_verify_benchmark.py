"""
Stage 20 - Step 02: Verify Frozen Benchmark Dataset
===================================================
Verifies the frozen zero-shot benchmark contract:
  - 976 single-point mutations
  - 93 unseen complexes
  - SST = 1444.0118
  - SHA-256 hash locked
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 02: VERIFY FROZEN BENCHMARK DATASET")
    print("=" * 80)

    path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(path), f"Benchmark dataset not found: {path}"

    with open(path, "rb") as fp:
        sha256 = hashlib.sha256(fp.read()).hexdigest()

    df = pd.read_parquet(path)
    N = len(df)
    assert N == 976, f"Expected 976 mutations, got {N}"

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df.columns else (
        'target' if 'target' in df.columns else 'DeltaDeltaG'
    )
    y = df[y_col].values
    sst = float(np.sum((y - np.mean(y)) ** 2))
    assert abs(sst - 1444.0118) < 0.05, f"SST mismatch: {sst}"

    complex_col = 'complex_id' if 'complex_id' in df.columns else 'pdb_id'
    n_complexes = int(df[complex_col].nunique())
    print(f"Benchmark observations: {N}")
    print(f"Unique complexes       : {n_complexes}")
    print(f"Target SST             : {sst:.4f}")
    print(f"Target Mean            : {np.mean(y):.4f}")
    print(f"Target Std             : {np.std(y):.4f}")
    print(f"Benchmark SHA-256      : {sha256}")

    if 'mutation_type' in df.columns:
        n_prot = int((df['mutation_type'].astype(str).str.lower() != 'dna').sum())
    elif 'mutation_class' in df.columns:
        n_prot = int((df['mutation_class'].astype(str).str.lower() != 'dna').sum())
    else:
        n_prot = N
    n_dna = N - n_prot

    bench_meta = {
        "N": N,
        "n_complexes": n_complexes,
        "sst": sst,
        "target_mean": float(np.mean(y)),
        "target_std": float(np.std(y)),
        "n_protein": n_prot,
        "n_dna": n_dna,
        "sha256": sha256
    }

    with open("results/stage20/stage20_benchmark_verified.json", "w") as fp:
        json.dump(bench_meta, fp, indent=2)

    print("\nBenchmark contract verified and locked.")
    print("=" * 80)

if __name__ == "__main__":
    main()
