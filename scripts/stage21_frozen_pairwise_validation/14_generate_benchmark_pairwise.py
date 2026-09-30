"""
Stage 21 - Step 14: Generate Benchmark Pairwise Latent Scores
============================================================
Extracts the zero-shot ensembled latent pairwise scores z_bench (N=976)
produced by the 5-fold cross-validated Siamese encoders.
Saves to data/stage21/benchmark_pairwise.npz.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 14: GENERATE BENCHMARK PAIRWISE LATENT SCORES")
    print("=" * 80)

    # 1. Load predictions
    data_pw = np.load("data/stage21/pairwise_predictions.npz")
    bench_z = data_pw['bench_z'].astype(np.float32)
    bench_z_folds = data_pw['bench_z_folds']

    assert len(bench_z) == 976, f"Expected 976, got {len(bench_z)}"

    print(f"Benchmark latent score statistics (N=976):")
    print(f"  Mean : {float(np.mean(bench_z)):.4f}, Std : {float(np.std(bench_z)):.4f}")
    print(f"  Min  : {float(np.min(bench_z)):.4f}, Max : {float(np.max(bench_z)):.4f}")

    np.savez_compressed(
        "data/stage21/benchmark_pairwise.npz",
        bench_z=bench_z,
        bench_z_folds=bench_z_folds
    )

    print("Benchmark pairwise latent scores successfully locked.")
    print("=" * 80)

if __name__ == "__main__":
    main()
