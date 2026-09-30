"""
Stage 23 - Step 03: Verify Stage 21 Alpha=0.15 Diagnostic Reference
===================================================================
Reproduces the Stage 21 diagnostic baseline:
  y_hat = y_champ + 0.15 * p_bench
Evaluates:
  Capital R² = 0.257009
  SSE = 1072.8873
  Pearson r = 0.5241
  MAE = 0.7252 kcal/mol
  RMSE = 1.0485 kcal/mol
Explicitly records this as a historical diagnostic reference to be tested
against OOF-selected models.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 03: VERIFY STAGE 21 ALPHA=0.15 DIAGNOSTIC")
    print("=" * 80)

    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)

    champ_data = np.load("data/stage21/benchmark_champion.npz")
    y_champ = champ_data['y_champ'].astype(np.float64)

    corr_data = np.load("data/stage21/benchmark_corrections.npz")
    p_bench = corr_data['r_hat_pairwise'].astype(np.float64)

    y_s21_015 = y_champ + 0.15 * p_bench

    SST_FROZEN = 1444.0118
    sse = float(np.sum((y_true - y_s21_015) ** 2))
    r2 = 1.0 - (sse / SST_FROZEN)
    r = float(np.corrcoef(y_true, y_s21_015)[0, 1])
    mae = float(np.mean(np.abs(y_true - y_s21_015)))
    rmse = float(np.sqrt(np.mean((y_true - y_s21_015) ** 2)))

    print(f"Stage 21 alpha=0.15 Diagnostic Reference (N={len(y_true)}):")
    print(f"  SSE        : {sse:.4f}")
    print(f"  Capital R² : {r2:.6f}")
    print(f"  Pearson r  : {r:.4f}")
    print(f"  MAE        : {mae:.4f} kcal/mol")
    print(f"  RMSE       : {rmse:.4f} kcal/mol")

    assert np.isclose(sse, 1072.8873, atol=1e-1), f"SSE mismatch: {sse} vs 1072.8873"
    assert np.isclose(r2, 0.257009, atol=1e-4), f"R² mismatch: {r2} vs 0.257009"

    summary = {
        "model": "Stage 21 alpha=0.15 diagnostic",
        "alpha": 0.15,
        "sse": sse,
        "capital_r2": r2,
        "pearson_r": r,
        "mae": mae,
        "rmse": rmse,
        "status": "VERIFIED_HISTORICAL_DIAGNOSTIC"
    }

    with open("results/stage23/stage21_alpha015_diagnostic.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nStage 21 alpha=0.15 diagnostic successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
