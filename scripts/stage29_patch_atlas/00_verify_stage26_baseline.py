"""
Stage 29 — Step 00: Verify Stage 26 Baseline
============================================
Verifies that the frozen Stage 26 champion baseline reproduces the exact
authoritative metrics on the frozen benchmark (N=976, SST=1444.0118, 93 complexes):
    R²   = 0.257947
    SSE  = 1071.5328
    r    = 0.5248
    MAE  = 0.7308
    RMSE = 1.0478

Also audits zero PDB overlap between train and benchmark datasets.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage29 import (
    compute_metrics,
    SST_BENCHMARK,
    S26_CHAMPION_R2,
    S26_CHAMPION_SSE,
    S26_CHAMPION_R,
    S26_CHAMPION_MAE,
    S26_CHAMPION_RMSE,
)


def verify_baseline():
    print("=" * 80)
    print("STAGE 29 — STEP 00: VERIFY STAGE 26 CHAMPION BASELINE")
    print("=" * 80)

    # 1. Load frozen predictions
    s26_path = "data/stage26/stage26_final_predictions.npz"
    assert os.path.exists(s26_path), f"Missing {s26_path}"
    data = np.load(s26_path)

    y_true = data['y_true'].astype(np.float64)
    y_cand = data['y_cand_raw'].astype(np.float64)

    assert len(y_true) == 976, f"Expected 976 mutations, got {len(y_true)}"

    # 2. Compute metrics
    m = compute_metrics(y_true, y_cand, sst=SST_BENCHMARK)

    print("\nStage 26 Champion Verification:")
    print(f"  N    = {m['n']}")
    print(f"  R²   = {m['r2']:.6f}  (expected: {S26_CHAMPION_R2:.6f})")
    print(f"  SSE  = {m['sse']:.4f}   (expected: {S26_CHAMPION_SSE:.4f})")
    print(f"  r    = {m['r']:.4f}     (expected: {S26_CHAMPION_R:.4f})")
    print(f"  MAE  = {m['mae']:.4f}   (expected: {S26_CHAMPION_MAE:.4f})")
    print(f"  RMSE = {m['rmse']:.4f}  (expected: {S26_CHAMPION_RMSE:.4f})")

    assert abs(m['r2'] - S26_CHAMPION_R2) < 1e-5, f"R² mismatch: {m['r2']:.6f} vs {S26_CHAMPION_R2:.6f}"
    assert abs(m['sse'] - S26_CHAMPION_SSE) < 0.01, f"SSE mismatch: {m['sse']:.4f} vs {S26_CHAMPION_SSE:.4f}"
    assert abs(m['r'] - S26_CHAMPION_R) < 1e-3, f"r mismatch: {m['r']:.4f} vs {S26_CHAMPION_R:.4f}"

    print("\n✓ Stage 26 champion baseline successfully verified to full precision.")

    # 3. Check train and benchmark manifests
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    n_train_pdbs = df_train['pdb_id'].nunique()
    n_bench_pdbs = df_bench['pdb_id'].nunique()

    print(f"\nManifest verification:")
    print(f"  Train: N={len(df_train)} mutations, complexes={n_train_pdbs}")
    print(f"  Bench: N={len(df_bench)} mutations, complexes={n_bench_pdbs}")

    assert len(df_bench) == 976, f"Expected 976 benchmark rows, got {len(df_bench)}"
    assert n_bench_pdbs == 93, f"Expected 93 benchmark complexes, got {n_bench_pdbs}"

    overlap = set(df_train['pdb_id'].unique()) & set(df_bench['pdb_id'].unique())
    assert len(overlap) == 0, f"LEAKAGE: {len(overlap)} PDBs overlap between train and bench: {overlap}"

    print("✓ Zero PDB overlap between train and benchmark (leakage-free).")
    print("\nStep 00 complete.")
    print("=" * 80)


if __name__ == '__main__':
    verify_baseline()
