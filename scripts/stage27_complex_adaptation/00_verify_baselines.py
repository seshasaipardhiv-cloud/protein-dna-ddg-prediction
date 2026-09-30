"""
Stage 27 - Step 00: Verify Baselines & Frozen Benchmark
======================================================
Verifies:
  1. Frozen Stage 25 champion (R² = 0.257947, SSE = 1071.5330)
  2. Stage 26 delivery (R² = 0.257947, SSE = 1071.5328)
  3. Frozen benchmark dataset integrity (N = 976, SST = 1444.0118, 93 unseen complexes)
  4. Strict zero PDB overlap between training and benchmark sets.
"""

import os
import sys
import numpy as np
import pandas as pd

def verify_baselines():
    print("=" * 80)
    print("STAGE 27 - STEP 00: VERIFY BASELINES & FROZEN BENCHMARK")
    print("=" * 80)

    # 1. Load benchmark manifest
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    assert os.path.exists(bench_path), f"Missing {bench_path}"
    assert os.path.exists(train_path), f"Missing {train_path}"

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    assert len(df_bench) == 976, f"Expected 976 benchmark mutations, got {len(df_bench)}"
    assert df_bench['pdb_id'].nunique() == 93, f"Expected 93 unseen complexes, got {df_bench['pdb_id'].nunique()}"

    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float64)
    sst = np.sum((y_bench - np.mean(y_bench)) ** 2)
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST=1444.0118, got {sst:.4f}"

    # PDB overlap
    overlap = set(df_train['pdb_id']).intersection(set(df_bench['pdb_id']))
    assert len(overlap) == 0, f"Critical leakage: PDB overlap detected: {overlap}"

    # 2. Verify Stage 25 and Stage 26 reference predictions
    s26_pred_path = "data/stage26/stage26_final_predictions.npz"
    assert os.path.exists(s26_pred_path), f"Missing {s26_pred_path}"
    s26_data = np.load(s26_pred_path)

    y_true = s26_data['y_true']
    y_stage25 = s26_data['y_stage25']
    y_cand_s26 = s26_data['y_cand_raw']

    sse_s25 = float(np.sum((y_true - y_stage25) ** 2))
    r2_s25 = float(1.0 - (sse_s25 / sst))
    assert np.isclose(r2_s25, 0.257947, atol=1e-5), f"Stage 25 R² mismatch: {r2_s25}"

    sse_s26 = float(np.sum((y_true - y_cand_s26) ** 2))
    r2_s26 = float(1.0 - (sse_s26 / sst))
    assert np.isclose(r2_s26, 0.257947, atol=1e-5), f"Stage 26 R² mismatch: {r2_s26}"

    print(f"Reference Metrics Verified (N=976, SST={sst:.4f}):")
    print(f"  Stage 25 Champion : R²={r2_s25:.6f}, SSE={sse_s25:.4f}")
    print(f"  Stage 26 Delivery : R²={r2_s26:.6f}, SSE={sse_s26:.4f}")
    print(f"  PDB Overlap       : 0 (ZERO LEAKAGE CONFIRMED)")
    print("Step 00 complete.")
    print("=" * 80)

if __name__ == '__main__':
    verify_baselines()
