"""
Stage 22 - Step 16: Generate Benchmark Alpha Features
=====================================================
Applies the pre-fitted training standardization and orthogonalizer to benchmark data:
  1. Standardized context vector C_bench (976, 23)
  2. Orthogonalized benchmark feature matrix X_orth_bench (976, 78)
Saves data/stage22/benchmark_alpha_features.npz.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.orthogonal_residual_engine import Orthogonalizer

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 16: GENERATE BENCHMARK ALPHA FEATURES")
    print("=" * 80)

    # 1. Load context features
    data_c = np.load("data/stage22/oof_adaptive_alpha_dataset.npz")
    C_bench = data_c['C_bench']

    # 2. Load orthogonalizer weights and benchmark features
    data_x_bench = np.load("data/stage22/mutation_state_bench.npz")
    X_bench = data_x_bench['X']

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    r_pw_bench = pred_data['r_pw_bench']

    orth_arts = np.load("data/stage22/orthogonal_training_artifacts.npz")
    orth = Orthogonalizer()
    orth.w_proj = orth_arts['w_proj']

    X_orth_bench = orth.transform(X_bench, r_pw_bench)

    print(f"C_bench shape: {C_bench.shape}")
    print(f"X_orth_bench shape: {X_orth_bench.shape}")

    np.savez_compressed(
        "data/stage22/benchmark_alpha_features.npz",
        C_bench=C_bench,
        X_orth_bench=X_orth_bench
    )

    print("Benchmark alpha and orthogonal features successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
