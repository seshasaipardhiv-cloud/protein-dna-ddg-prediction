"""
Stage 23 - Step 01: Verify Historical Champion Baseline
========================================================
Confirms the official Stage 14/15 Champion baseline metrics on the 976 benchmark:
  Capital R² = 0.2497
  SSE = 1083.5003
  Pearson r = 0.5236
  MAE = 0.7366 kcal/mol
  RMSE = 1.0536 kcal/mol
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 01: VERIFY HISTORICAL CHAMPION BASELINE")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)

    champ_data = np.load("data/stage21/benchmark_champion.npz")
    y_champ = champ_data['y_champ'].astype(np.float64)

    N = len(y_true)
    assert N == 976, f"Expected 976 benchmark mutations, got {N}"

    SST_FROZEN = 1444.0118
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_champ) ** 2))
    r2 = 1.0 - (sse / SST_FROZEN)
    r = float(np.corrcoef(y_true, y_champ)[0, 1])
    mae = float(np.mean(np.abs(y_true - y_champ)))
    rmse = float(np.sqrt(np.mean((y_true - y_champ) ** 2)))

    print(f"Historical Champion Benchmark Performance (N={N}):")
    print(f"  SST Frozen : {SST_FROZEN:.4f} (Calculated: {sst:.4f})")
    print(f"  SSE        : {sse:.4f}")
    print(f"  Capital R² : {r2:.6f}")
    print(f"  Pearson r  : {r:.4f}")
    print(f"  MAE        : {mae:.4f} kcal/mol")
    print(f"  RMSE       : {rmse:.4f} kcal/mol")

    assert np.isclose(sse, 1083.5003, atol=1e-1), f"Champion SSE mismatch: {sse} vs 1083.5003"
    assert np.isclose(r2, 0.2497, atol=1e-3), f"Champion R² mismatch: {r2} vs 0.2497"

    summary = {
        "N": N,
        "sst_frozen": SST_FROZEN,
        "sst_calculated": sst,
        "sse": sse,
        "capital_r2": r2,
        "pearson_r": r,
        "mae": mae,
        "rmse": rmse
    }

    with open("results/stage23/historical_champion_verified.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nHistorical Champion baseline successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
