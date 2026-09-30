"""
Stage 22 - Step 00: Verify Stage 21 Working Champion
====================================================
Verifies:
  1. Stage 21 working champion (alpha = 0.15):
     Capital R² = 0.2570 (0.257009)
     SSE = 1072.8873
     Pearson r = 0.5241
     MAE = 0.7252 kcal/mol
     RMSE = 1.0485 kcal/mol
  2. Historical Stage 14/15 baseline reference:
     Capital R² = 0.2497
     SSE = 1083.5003
Saves results/stage22/stage22_champion_verified.json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 00: VERIFY STAGE 21 WORKING CHAMPION")
    print("=" * 80)

    # 1. Load benchmark truth and champion
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    df_champ_bench = pd.read_parquet("results/stage21/base/stage14_champion_bench.parquet")
    pw_bench = np.load("data/stage21/benchmark_pairwise.npz")

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_bench.columns else (
        'target' if 'target' in df_bench.columns else 'DeltaDeltaG'
    )
    y_true = df_bench[y_col].values.astype(np.float32)
    y_champ = df_champ_bench['stage14_final_pred'].values.astype(np.float32)
    bench_z = pw_bench['bench_z'].astype(np.float32)

    N = len(y_true)
    assert N == 976, f"Expected 976 mutations, got {N}"

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert abs(sst - 1444.0118) < 0.05, f"SST mismatch: {sst}"

    # Historical baseline (Stage 14/15)
    sse_champ = float(np.sum((y_true - y_champ) ** 2))
    r2_champ = 1.0 - (sse_champ / sst)
    r_champ = float(np.corrcoef(y_true, y_champ)[0, 1])

    print(f"Historical Stage 14/15 Baseline (N=976):")
    print(f"  Capital R² : {r2_champ:.4f} (target ~0.2497)")
    print(f"  SSE        : {sse_champ:.4f} (target ~1083.5003)")
    print(f"  Pearson r  : {r_champ:.4f}")

    assert abs(sse_champ - 1083.5003) < 0.1

    # Stage 21 Working Champion (alpha = 0.15)
    r_pw = bench_z - y_champ
    y_s21_champ = y_champ + 0.15 * r_pw

    sse_s21 = float(np.sum((y_true - y_s21_champ) ** 2))
    r2_s21 = 1.0 - (sse_s21 / sst)
    r_s21 = float(np.corrcoef(y_true, y_s21_champ)[0, 1])
    mae_s21 = float(np.mean(np.abs(y_true - y_s21_champ)))
    rmse_s21 = float(np.sqrt(np.mean((y_true - y_s21_champ) ** 2)))

    print(f"\nStage 21 Working Champion (alpha = 0.15):")
    print(f"  Capital R² : {r2_s21:.6f} (target ~0.2570)")
    print(f"  SSE        : {sse_s21:.4f} (target ~1072.8873)")
    print(f"  Pearson r  : {r_s21:.4f} (target ~0.5241)")
    print(f"  MAE        : {mae_s21:.4f} (target ~0.7252)")
    print(f"  RMSE       : {rmse_s21:.4f} (target ~1.0485)")

    assert abs(r2_s21 - 0.2570) < 0.0005, f"Stage 21 R² mismatch: {r2_s21}"
    assert abs(sse_s21 - 1072.8873) < 0.1, f"Stage 21 SSE mismatch: {sse_s21}"

    summary = {
        "N": N,
        "sst": sst,
        "historical_champion": {
            "name": "Stage 14/15 Champion",
            "capital_r2": r2_champ,
            "sse": sse_champ,
            "pearson_r": r_champ
        },
        "working_champion": {
            "name": "Stage 21 alpha=0.15 Diagnostic Champion",
            "alpha": 0.15,
            "capital_r2": r2_s21,
            "sse": sse_s21,
            "pearson_r": r_s21,
            "mae": mae_s21,
            "rmse": rmse_s21
        },
        "promotion_threshold": {
            "required_r2": "> 0.2570",
            "required_sse": "< 1072.8873"
        }
    }

    os.makedirs("results/stage22", exist_ok=True)
    with open("results/stage22/stage22_champion_verified.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nStage 21 working champion successfully verified and locked as Stage 22 baseline.")
    print("=" * 80)

if __name__ == "__main__":
    main()
