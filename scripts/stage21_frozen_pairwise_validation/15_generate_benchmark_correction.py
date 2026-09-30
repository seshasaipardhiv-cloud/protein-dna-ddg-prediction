"""
Stage 21 - Step 15: Generate Benchmark Corrections & Negative Controls
======================================================================
Computes the primary pairwise correction field:
  r_hat_pairwise = z_bench - y_champ
and generates the 3 negative control correction fields:
  1. Control C: Matched random Gaussian noise correction
  2. Control D: Shuffled pairwise correction
  3. Control E: Absolute model residual correction (y_abs - y_champ)
Saves to data/stage21/benchmark_corrections.npz.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.negative_controls import (
    generate_shuffled_pairwise_correction,
    generate_matched_random_correction,
    generate_absolute_residual_correction
)

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 15: GENERATE BENCHMARK CORRECTIONS & NEGATIVE CONTROLS")
    print("=" * 80)

    # 1. Load data
    champ_data = np.load("data/stage21/benchmark_champion.npz")
    pw_data = np.load("data/stage21/benchmark_pairwise.npz")

    y_champ = champ_data['y_champ']
    bench_z = pw_data['bench_z']

    # Primary pairwise correction
    r_hat_pairwise = (bench_z - y_champ).astype(np.float32)

    # Control C: Matched random Gaussian noise
    r_hat_random = generate_matched_random_correction(r_hat_pairwise, seed=42)

    # Control D: Shuffled pairwise correction
    r_hat_shuffled = generate_shuffled_pairwise_correction(bench_z, y_champ, seed=42)

    # Control E: Absolute model residual correction
    abs_data = np.load("data/stage20/absolute_predictions.npz")
    y_abs = abs_data['bench_abs'].astype(np.float32)
    r_hat_absolute = generate_absolute_residual_correction(y_abs, y_champ)

    print("Correction Fields Statistics (N=976):")
    print(f"  Primary Pairwise  : Mean = {np.mean(r_hat_pairwise):.4f}, Std = {np.std(r_hat_pairwise):.4f}")
    print(f"  Control C (Random): Mean = {np.mean(r_hat_random):.4f}, Std = {np.std(r_hat_random):.4f}")
    print(f"  Control D (Shuff) : Mean = {np.mean(r_hat_shuffled):.4f}, Std = {np.std(r_hat_shuffled):.4f}")
    print(f"  Control E (Abs)   : Mean = {np.mean(r_hat_absolute):.4f}, Std = {np.std(r_hat_absolute):.4f}")

    np.savez_compressed(
        "data/stage21/benchmark_corrections.npz",
        r_hat_pairwise=r_hat_pairwise,
        r_hat_random=r_hat_random,
        r_hat_shuffled=r_hat_shuffled,
        r_hat_absolute=r_hat_absolute,
        y_abs=y_abs
    )

    print("Benchmark correction fields and negative controls successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
