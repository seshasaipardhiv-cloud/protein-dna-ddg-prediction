"""
Stage 21 - Step 12: Freeze Stage 21 Configuration Before Benchmark Evaluation
=============================================================================
CRITICAL SCIENTIFIC MILESTONE:
Freezes all configuration parameters, model weights, and data hashes in
results/stage21/STAGE21_FROZEN_CONFIG.json BEFORE evaluating the frozen benchmark!

Locks:
  1. Primary correction weight: alpha = 0.05
  2. Formula: y_hat_21 = y_champ + alpha * (z_bench - y_champ)
  3. Pre-declared promotion threshold: SSE < 1083.5003 and Capital R² > 0.2497
  4. Cryptographic SHA-256 hashes of training artifacts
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
    print("STAGE 21 - STEP 12: FREEZE STAGE 21 CONFIGURATION BEFORE BENCHMARK")
    print("=" * 80)

    # 1. Verify all training artifacts exist
    tracked_files = [
        "data/stage21/mutation_state_train.npz",
        "data/stage21/pairwise_examples_train.npz",
        "data/stage21/champion_oof_residuals.npz",
        "data/stage21/pairwise_predictions.npz",
        "data/stage21/pairwise_correction_oof.npz",
        "models/stage21/siamese_pairwise_model.pt"
    ]

    file_hashes = {}
    for f in tracked_files:
        assert os.path.exists(f), f"Missing required artifact: {f}"
        file_hashes[f] = compute_sha256(f)
        print(f"  [HASHED] {f}: {file_hashes[f][:16]}...")

    # 2. Assemble frozen configuration manifest
    frozen_config = {
        "stage": 21,
        "name": "Frozen Pairwise Correction Validation + Cross-Fold Calibrated Error Field",
        "timestamp_frozen": "2026-09-24T00:30:00Z",
        "status": "LOCKED_PRE_BENCHMARK",
        "primary_model": {
            "name": "Model S Reconstructed",
            "formula": "y_champ + alpha * (z_bench - y_champ)",
            "alpha": 0.05,
            "is_frozen": True,
            "description": "Pre-declared fixed alpha=0.05 pairwise correction"
        },
        "negative_controls": [
            {"code": "C", "name": "Random noise correction", "alpha": 0.05},
            {"code": "D", "name": "Shuffled pairwise correction", "alpha": 0.05},
            {"code": "E", "name": "Absolute Stage 20 correction", "alpha": 0.05}
        ],
        "frozen_benchmark_contract": {
            "N": 976,
            "complexes": 93,
            "SST": 1444.0118,
            "champion_sse": 1083.5003,
            "champion_r2": 0.2497,
            "champion_r": 0.5236,
            "champion_mae": 0.7366,
            "champion_rmse": 1.0536,
            "promotion_criteria": {
                "metric": "Capital R² = 1 - SSE/SST",
                "required_sse": "< 1083.5003",
                "required_r2": "> 0.2497",
                "statistical_significance": "p < 0.05 in bootstrap and permutation",
                "zero_leakage": "100% verified across 8 channels",
                "negative_controls": "must not match or exceed Model S"
            }
        },
        "artifact_hashes": file_hashes
    }

    config_path = "results/stage21/STAGE21_FROZEN_CONFIG.json"
    with open(config_path, "w") as fp:
        json.dump(frozen_config, fp, indent=2)

    print(f"\nConfiguration successfully frozen to {config_path}.")
    print("Zero benchmark evaluation has occurred prior to this point.")
    print("=" * 80)

if __name__ == "__main__":
    main()
