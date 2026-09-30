"""
Stage 22 - Step 03: Verify Stage 21 Champion Predictions & Residual Target
==========================================================================
Computes and locks the baseline Stage 21 (alpha = 0.15) predictions:
  y_S21_oof   = y_champ_oof + 0.15 * (z_oof - y_champ_oof)
  y_S21_bench = y_champ_bench + 0.15 * (z_bench - y_champ_bench)
Computes residual target for Stage 22 orthogonal residual learning:
  r_21_oof = y_train - y_S21_oof
Saves data/stage22/stage21_champion_predictions.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 03: VERIFY STAGE 21 CHAMPION PREDICTIONS & RESIDUALS")
    print("=" * 80)

    # 1. Training OOF
    champ_oof_data = np.load("data/stage21/champion_oof_residuals.npz")
    pw_data = np.load("data/stage21/pairwise_predictions.npz")

    y_train = champ_oof_data['y_train'].astype(np.float32)
    y_champ_oof = champ_oof_data['y_champ_oof'].astype(np.float32)
    z_oof = pw_data['oof_z'].astype(np.float32)

    r_pw_oof = (z_oof - y_champ_oof).astype(np.float32)
    y_s21_oof = (y_champ_oof + 0.15 * r_pw_oof).astype(np.float32)
    r_21_oof = (y_train - y_s21_oof).astype(np.float32)

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ_oof = float(np.sum((y_train - y_champ_oof) ** 2))
    sse_s21_oof = float(np.sum((y_train - y_s21_oof) ** 2))

    print(f"Training OOF Performance (N={len(y_train)}):")
    print(f"  Champion OOF SSE : {sse_champ_oof:.4f} (R² = {1.0 - sse_champ_oof/sst_train:.4f})")
    print(f"  Stage 21 OOF SSE : {sse_s21_oof:.4f} (R² = {1.0 - sse_s21_oof/sst_train:.4f})")
    print(f"  Stage 21 OOF ΔSSE: {sse_s21_oof - sse_champ_oof:+.4f}")

    # 2. Benchmark
    champ_bench_data = np.load("data/stage21/benchmark_champion.npz")
    y_true_bench = champ_bench_data['y_true'].astype(np.float32)
    y_champ_bench = champ_bench_data['y_champ'].astype(np.float32)
    bench_z = pw_data['bench_z'].astype(np.float32)

    r_pw_bench = (bench_z - y_champ_bench).astype(np.float32)
    y_s21_bench = (y_champ_bench + 0.15 * r_pw_bench).astype(np.float32)

    sst_bench = float(np.sum((y_true_bench - np.mean(y_true_bench)) ** 2))
    sse_s21_bench = float(np.sum((y_true_bench - y_s21_bench) ** 2))
    r2_s21_bench = 1.0 - (sse_s21_bench / sst_bench)

    print(f"\nBenchmark Performance (N={len(y_true_bench)}):")
    print(f"  Stage 21 Benchmark SSE : {sse_s21_bench:.4f} (target 1072.8873)")
    print(f"  Stage 21 Benchmark R²  : {r2_s21_bench:.6f} (target 0.2570)")

    assert abs(sse_s21_bench - 1072.8873) < 0.1

    os.makedirs("data/stage22", exist_ok=True)
    np.savez_compressed(
        "data/stage22/stage21_champion_predictions.npz",
        y_train=y_train,
        y_champ_oof=y_champ_oof,
        z_oof=z_oof,
        r_pw_oof=r_pw_oof,
        y_s21_oof=y_s21_oof,
        r_21_oof=r_21_oof,
        y_true_bench=y_true_bench,
        y_champ_bench=y_champ_bench,
        bench_z=bench_z,
        r_pw_bench=r_pw_bench,
        y_s21_bench=y_s21_bench
    )

    print("Stage 21 champion predictions and residual target successfully saved.")
    print("=" * 80)

if __name__ == "__main__":
    main()
