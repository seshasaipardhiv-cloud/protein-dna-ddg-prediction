"""
Stage 23 - Step 05: Rebuild Pairwise OOF & Benchmark Signals
============================================================
Rebuilds the relative pairwise correction signal:
  p_i = z_i - y_champ_i
on:
  1. 850 training mutations (using 5-fold OOF z_oof)
  2. 976 benchmark mutations (using ensemble z_bench)
Saves to data/stage23/pairwise_oof_corrections.npz.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 05: REBUILD PAIRWISE OOF & BENCHMARK SIGNALS")
    print("=" * 80)

    # 1. Load pairwise predictions
    src_pw = np.load("data/stage21/pairwise_predictions.npz")
    oof_z = src_pw['oof_z'].astype(np.float32)
    bench_z = src_pw['bench_z'].astype(np.float32)

    # 2. Load champion predictions
    champ_oof = np.load("data/stage23/champion_oof_residuals.npz")
    y_champ_oof = champ_oof['y_champ_oof'].astype(np.float32)

    champ_bench = np.load("data/stage21/benchmark_champion.npz")
    y_champ_bench = champ_bench['y_champ'].astype(np.float32)

    # 3. Compute pairwise signal p = z - y_champ
    p_train = (oof_z - y_champ_oof).astype(np.float32)
    p_bench = (bench_z - y_champ_bench).astype(np.float32)

    print(f"Pairwise Correction Signal p statistics:")
    print(f"  Train OOF (N={len(p_train)}) : Mean={float(np.mean(p_train)):.4f}, Std={float(np.std(p_train)):.4f}, Min={float(np.min(p_train)):.4f}, Max={float(np.max(p_train)):.4f}")
    print(f"  Benchmark (N={len(p_bench)}) : Mean={float(np.mean(p_bench)):.4f}, Std={float(np.std(p_bench)):.4f}, Min={float(np.min(p_bench)):.4f}, Max={float(np.max(p_bench)):.4f}")

    os.makedirs("data/stage23", exist_ok=True)
    np.savez_compressed(
        "data/stage23/pairwise_oof_corrections.npz",
        p_train=p_train,
        p_bench=p_bench,
        oof_z=oof_z,
        bench_z=bench_z,
        y_champ_oof=y_champ_oof,
        y_champ_bench=y_champ_bench
    )

    print("\nPairwise correction signals rebuilt successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
