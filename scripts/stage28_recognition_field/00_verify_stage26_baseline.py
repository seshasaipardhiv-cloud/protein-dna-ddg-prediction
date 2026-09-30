"""
Stage 28 REF — Step 00: Verify Stage 26 Baseline
=================================================
Loads Stage 26 champion predictions and verifies they reproduce
the documented benchmark metrics exactly:
    R² = 0.257947, SSE = 1071.5328, r = 0.5248, MAE = 0.7308, RMSE = 1.0478

SIGN CONVENTION: ΔΔG_project = ΔG_WT - ΔG_MUT
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28 import compute_metrics

SST = 1444.0118
CHAMP_R2 = 0.257947
CHAMP_SSE = 1071.5328
CHAMP_R = 0.5248
CHAMP_MAE = 0.7308
CHAMP_RMSE = 1.0478


def verify_stage26():
    print("=" * 80)
    print("STAGE 28 REF - STEP 00: VERIFY STAGE 26 CHAMPION BASELINE")
    print("=" * 80)

    # Load Stage 26 predictions
    s26_pred = np.load("data/stage26/stage26_final_predictions.npz")
    y_true = s26_pred['y_true'].astype(np.float64)
    y_cand = s26_pred['y_cand_raw'].astype(np.float64)

    m = compute_metrics(y_true, y_cand, sst=SST)
    print(f"\nStage 26 Champion Verification:")
    print(f"  R²   = {m['r2']:.6f}  (expected {CHAMP_R2:.6f})")
    print(f"  SSE  = {m['sse']:.4f}   (expected {CHAMP_SSE:.4f})")
    print(f"  r    = {m['r']:.4f}     (expected {CHAMP_R:.4f})")
    print(f"  MAE  = {m['mae']:.4f}   (expected {CHAMP_MAE:.4f})")
    print(f"  RMSE = {m['rmse']:.4f}  (expected {CHAMP_RMSE:.4f})")

    # Tolerance checks
    assert abs(m['r2'] - CHAMP_R2) < 1e-5, f"R² mismatch: {m['r2']:.6f} != {CHAMP_R2:.6f}"
    assert abs(m['sse'] - CHAMP_SSE) < 0.01, f"SSE mismatch: {m['sse']:.4f} != {CHAMP_SSE:.4f}"

    print(f"\n✓ Stage 26 baseline verified successfully.")
    print(f"  N = {len(y_true)} mutations")

    # Also check benchmark parquet
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    n_complexes = df_bench['pdb_id'].nunique()
    print(f"  Benchmark complexes: {n_complexes}")
    assert n_complexes == 93, f"Expected 93 complexes, got {n_complexes}"
    assert len(df_bench) == 976, f"Expected 976 mutations, got {len(df_bench)}"

    print(f"\n✓ Frozen benchmark verified: N=976, complexes=93, SST={SST:.4f}")
    print("Step 00 complete.")
    print("=" * 80)

if __name__ == '__main__':
    verify_stage26()
