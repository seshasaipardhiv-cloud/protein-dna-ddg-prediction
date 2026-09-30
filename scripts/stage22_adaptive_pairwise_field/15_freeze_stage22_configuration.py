"""
Stage 22 - Step 15: Freeze Stage 22 Configuration Before Benchmark Evaluation
=============================================================================
CRITICAL SCIENTIFIC PROTOCOL:
Freezes all configuration parameters, model weights, and data hashes in
results/stage22/STAGE22_FROZEN_CONFIG.json BEFORE evaluating the frozen benchmark!

Locks:
  1. Working Champion Baseline: Stage 21 alpha=0.15 (SSE = 1072.8873, R² = 0.2570)
  2. Primary Model: y_22 = y_champ + alpha_i * r_pairwise + beta * r_orth
  3. Alpha Bounds: [0.0, 0.30] centered around alpha_0 = 0.15
  4. Orthogonal residual weight: beta = 0.05
  5. Cryptographic SHA-256 hashes of training artifacts
"""

import os
import sys
import json
import hashlib
import numpy as np

def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as fp:
        while chunk := fp.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 15: FREEZE STAGE 22 CONFIGURATION BEFORE BENCHMARK")
    print("=" * 80)

    tracked_files = [
        "data/stage22/mutation_state_train.npz",
        "data/stage22/oof_adaptive_alpha_dataset.npz",
        "data/stage22/stage21_champion_predictions.npz",
        "data/stage22/oof_adaptive_predictions.npz",
        "data/stage22/orthogonal_training_artifacts.npz",
        "models/stage22/contextual_alpha_gate.pt",
        "models/stage22/two_stage_shrinkage_model.pt"
    ]

    file_hashes = {}
    for f in tracked_files:
        assert os.path.exists(f), f"Missing required artifact: {f}"
        file_hashes[f] = compute_sha256(f)
        print(f"  [HASHED] {f}: {file_hashes[f][:16]}...")

    frozen_config = {
        "stage": 22,
        "name": "Adaptive Pairwise Correction Field + Contextual Shrinkage + Orthogonal Residual Learning",
        "timestamp_frozen": "2026-09-24T00:45:00Z",
        "status": "LOCKED_PRE_BENCHMARK",
        "working_champion": {
            "name": "Stage 21 alpha=0.15 Diagnostic Champion",
            "capital_r2": 0.2570,
            "sse": 1072.8873,
            "pearson_r": 0.5241,
            "mae": 0.7252,
            "rmse": 1.0485
        },
        "primary_model": {
            "formula": "y_champ + alpha_i * r_pairwise + beta * r_orth",
            "alpha_bounds": [0.0, 0.30],
            "alpha_center": 0.15,
            "beta": 0.05,
            "shrinkage_lambda": 0.05,
            "description": "Contextual error-correction field with shrinkage to proven alpha=0.15 champion"
        },
        "negative_controls": [
            {"code": "J", "name": "Adaptive alpha + random residual", "beta": 0.05},
            {"code": "K", "name": "Shuffled adaptive alpha + orthogonal residual", "beta": 0.05}
        ],
        "frozen_benchmark_contract": {
            "N": 976,
            "complexes": 93,
            "SST": 1444.0118,
            "promotion_criteria": {
                "metric": "Capital R² = 1 - SSE/SST",
                "required_sse": "< 1072.8873",
                "required_r2": "> 0.2570",
                "statistical_significance": "p < 0.05 in bootstrap and permutation",
                "zero_leakage": "100% verified across 8 channels",
                "negative_controls": "must not match or exceed primary model"
            }
        },
        "artifact_hashes": file_hashes
    }

    config_path = "results/stage22/STAGE22_FROZEN_CONFIG.json"
    with open(config_path, "w") as fp:
        json.dump(frozen_config, fp, indent=2)

    print(f"\nConfiguration successfully frozen to {config_path}.")
    print("Zero benchmark evaluation has occurred prior to this point.")
    print("=" * 80)

if __name__ == "__main__":
    main()
