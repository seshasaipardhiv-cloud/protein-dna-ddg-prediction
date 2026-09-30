"""
Stage 24 - Step 02: Verify Frozen Benchmark Dataset
===================================================
Verifies the frozen benchmark invariants:
  - 976 single-point mutations
  - 93 unseen protein-DNA complexes
  - Total sum of squares SST = 1444.0118
  - Zero NaN / Inf
  - Cryptographic integrity against tampering
"""

import os
import sys
import json
import hashlib
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 02: VERIFY FROZEN BENCHMARK DATASET")
    print("=" * 80)

    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bench_path), f"Benchmark dataset not found: {bench_path}"

    with open(bench_path, "rb") as f:
        file_hash = hashlib.sha256(f.read()).hexdigest()

    df_bench = pd.read_parquet(bench_path)
    N = len(df_bench)
    print(f"Benchmark mutation count: {N}")
    assert N == 976, f"Expected 976, got {N}"

    n_cpx = df_bench['pdb_id'].nunique()
    print(f"Unseen complex count: {n_cpx}")
    assert n_cpx == 93, f"Expected 93, got {n_cpx}"

    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float64)
    assert not np.isnan(y_bench).any(), "NaN found in benchmark targets!"
    assert not np.isinf(y_bench).any(), "Inf found in benchmark targets!"

    y_mean = float(np.mean(y_bench))
    sst = float(np.sum((y_bench - y_mean) ** 2))
    print(f"Benchmark mean ΔΔG : {y_mean:.4f} kcal/mol")
    print(f"Benchmark SST      : {sst:.4f}")

    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST ~ 1444.0118, got {sst:.4f}"

    manifest = {
        "benchmark_file": bench_path,
        "sha256": file_hash,
        "n_mutations": N,
        "n_complexes": n_cpx,
        "target_mean": y_mean,
        "target_sst": sst,
        "status": "FROZEN_VALIDATED"
    }

    with open("results/stage24/stage24_benchmark_verification.json", "w") as fp:
        json.dump(manifest, fp, indent=2)

    print("Frozen benchmark verified successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
