"""
Stage 22 - Step 17: Generate Benchmark Stage 22 Predictions & Controls
======================================================================
Predicts zero-shot:
  1. alpha_bench from ContextualAlphaGate
  2. alpha_two_stage_bench from TwoStageShrinkageModel
  3. r_orth_bench from OrthogonalResidualModel
Generates negative controls:
  - Random alpha (matched stats)
  - Shuffled alpha
  - Random residual noise
Saves data/stage22/benchmark_stage22_predictions.npz.
"""

import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.adaptive_alpha_engine import ContextualAlphaGate, TwoStageShrinkageModel
from src.models.stage22.orthogonal_residual_engine import OrthogonalResidualModel
from src.models.stage22.negative_controls import (
    generate_random_alpha,
    generate_shuffled_alpha,
    generate_random_pairwise_correction
)

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 17: GENERATE BENCHMARK PREDICTIONS & CONTROLS")
    print("=" * 80)

    # 1. Load benchmark features
    bm_feats = np.load("data/stage22/benchmark_alpha_features.npz")
    C_bench = bm_feats['C_bench']
    X_orth_bench = bm_feats['X_orth_bench']

    # 2. Predict adaptive alpha
    gate = ContextualAlphaGate(in_dim=C_bench.shape[1])
    gate.linear.load_state_dict(torch.load("models/stage22/contextual_alpha_gate.pt"))
    alpha_bench = gate.predict_alpha(C_bench)

    ts_model = TwoStageShrinkageModel(in_dim=C_bench.shape[1])
    ts_model.linear.load_state_dict(torch.load("models/stage22/two_stage_shrinkage_model.pt"))
    alpha_ts_bench = ts_model.predict_alpha(C_bench)

    # 3. Predict orthogonal residual
    orth_arts = np.load("data/stage22/orthogonal_training_artifacts.npz")
    res_model = OrthogonalResidualModel(alpha_ridge=50.0, max_residual=0.8)
    res_model.regressor.coef_ = orth_arts['coef']
    res_model.regressor.intercept_ = float(orth_arts['intercept'])
    r_orth_bench = res_model.predict(X_orth_bench)

    # 4. Generate negative controls
    alpha_random = generate_random_alpha(alpha_bench, seed=42)
    alpha_shuffled = generate_shuffled_alpha(alpha_bench, seed=42)

    rng = np.random.RandomState(42)
    r_orth_random = rng.normal(loc=float(np.mean(r_orth_bench)), scale=float(np.std(r_orth_bench)), size=len(r_orth_bench)).astype(np.float32)

    print(f"Benchmark Adaptive Alpha Statistics (N={len(alpha_bench)}):")
    print(f"  Mean   : {float(np.mean(alpha_bench)):.4f}")
    print(f"  Median : {float(np.median(alpha_bench)):.4f}")
    print(f"  Std    : {float(np.std(alpha_bench)):.4f}")
    print(f"  Min    : {float(np.min(alpha_bench)):.4f}, Max: {float(np.max(alpha_bench)):.4f}")

    print(f"\nBenchmark Orthogonal Residual Statistics:")
    print(f"  Mean   : {float(np.mean(r_orth_bench)):.4f}")
    print(f"  Std    : {float(np.std(r_orth_bench)):.4f}")

    np.savez_compressed(
        "data/stage22/benchmark_stage22_predictions.npz",
        alpha_bench=alpha_bench,
        alpha_ts_bench=alpha_ts_bench,
        r_orth_bench=r_orth_bench,
        alpha_random=alpha_random,
        alpha_shuffled=alpha_shuffled,
        r_orth_random=r_orth_random
    )

    print("Benchmark predictions and negative controls successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
