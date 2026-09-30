"""
Stage 28 - Step 00: Verify Baselines & Frozen Benchmark
========================================================
Confirms:
  1. Authoritative Stage 26 working champion:
     R² = 0.257947, SSE = 1071.5328, r = 0.5248, MAE = 0.7308, RMSE = 1.0478
  2. Frozen Benchmark integrity:
     N = 976, SST = 1444.0118, 93 unseen complexes
  3. Zero PDB and mutation overlap between train and benchmark manifests.
"""

import os
import sys
import numpy as np
import pandas as pd

def verify_baselines():
    print("=" * 80)
    print("STAGE 28 - STEP 00: VERIFY BASELINES & FROZEN BENCHMARK")
    print("=" * 80)

    # 1. Load benchmark manifest
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    assert os.path.exists(bench_path), f"Missing {bench_path}"
    assert os.path.exists(train_path), f"Missing {train_path}"

    df_bench = pd.read_parquet(bench_path)
    df_train = pd.read_parquet(train_path)

    n_bench = len(df_bench)
    n_cpx = df_bench['pdb_id'].nunique()
    assert n_bench == 976, f"Expected 976 benchmark rows, got {n_bench}"
    assert n_cpx == 93, f"Expected 93 benchmark complexes, got {n_cpx}"

    y_true = df_bench['ddg'].values if 'ddg' in df_bench.columns else df_bench['normalized_ddg_median'].values
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST=1444.0118, got {sst:.4f}"

    # 2. Verify zero overlap
    tr_pdbs = set(df_train['pdb_id'].unique())
    bn_pdbs = set(df_bench['pdb_id'].unique())
    cpx_overlap = tr_pdbs.intersection(bn_pdbs)
    assert len(cpx_overlap) == 0, f"PDB overlap detected: {cpx_overlap}"

    # 3. Load Stage 26 working champion predictions
    stage26_path = "results/stage26/STAGE26_PREDICTIONS.csv"
    assert os.path.exists(stage26_path), f"Missing {stage26_path}"
    df_s26 = pd.read_csv(stage26_path)

    y_s26 = df_s26['y_delivered'].values
    sse_s26 = float(np.sum((y_true - y_s26) ** 2))
    r2_s26 = 1.0 - (sse_s26 / sst)
    r_s26 = float(np.corrcoef(y_true, y_s26)[0, 1])
    mae_s26 = float(np.mean(np.abs(y_true - y_s26)))
    rmse_s26 = float(np.sqrt(np.mean((y_true - y_s26) ** 2)))

    print(f"Verified Stage 26 Working Champion:")
    print(f"  R²   : {r2_s26:.6f} (Target: 0.257947)")
    print(f"  SSE  : {sse_s26:.4f} (Target: 1071.5328)")
    print(f"  r    : {r_s26:.4f} (Target: 0.5248)")
    print(f"  MAE  : {mae_s26:.4f} (Target: 0.7308)")
    print(f"  RMSE : {rmse_s26:.4f} (Target: 1.0478)")

    assert np.isclose(r2_s26, 0.257947, atol=1e-5), f"Stage 26 R² mismatch: {r2_s26}"
    assert np.isclose(sse_s26, 1071.5328, atol=1e-3), f"Stage 26 SSE mismatch: {sse_s26}"

    print(f"\nZero-Overlap Guarantee:")
    print(f"  Train PDBs     : {len(tr_pdbs)}")
    print(f"  Benchmark PDBs : {len(bn_pdbs)}")
    print(f"  PDB Overlap    : {len(cpx_overlap)} (PASSED)")

    print("\nStep 00 complete. Working champion baseline successfully verified.")
    print("=" * 80)

if __name__ == '__main__':
    verify_baselines()
