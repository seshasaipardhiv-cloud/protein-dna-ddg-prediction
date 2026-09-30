"""
Stage 23 - Step 19: Freeze Stage 23 Configuration
=================================================
Locks the Stage 23 configuration and parameters BEFORE touching the benchmark:
  - Selected OOF model type and parameters
  - Knots / alpha / saturation bounds
  - Dataset hashes (train, benchmark, pairwise)
  - Code hashes
Saves to results/stage23/STAGE23_FROZEN_CONFIG.json.
After this file is created, zero benchmark-driven tuning is permitted.
"""

import os
import sys
import json
import hashlib

def get_sha256(path):
    if not os.path.exists(path):
        return "MISSING"
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 19: FREEZE STAGE 23 CONFIGURATION")
    print("=" * 80)

    # 1. Load OOF selection
    with open("results/stage23/stage23_oof_evaluation_summary.json", "r") as fp:
        oof_eval = json.load(fp)
    best_model_key = oof_eval['best_oof_model']

    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_opt = json.load(fp)

    # 2. Collect dataset and model hashes
    tracked_files = [
        "data/stage23/pairwise_residual_dataset.npz",
        "data/stage23/pairwise_oof_corrections.npz",
        "data/stage23/grouped_oof_predictions.npz",
        "data/stage23/orthogonal_secondary_features.npz",
        "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
        "src/models/stage23/calibration_engine.py",
        "src/models/stage23/orthogonal_features.py",
        "src/models/stage23/negative_controls.py",
        "src/models/stage23/statistical_testing.py"
    ]

    file_hashes = {f: get_sha256(f) for f in tracked_files}

    frozen_config = {
        "stage": 23,
        "name": "OOF-Optimal Global Pairwise Calibration",
        "status": "LOCKED_PRE_BENCHMARK",
        "selected_oof_primary_model": best_model_key,
        "oof_optimal_alpha": lin_opt['alpha_star'],
        "candidate_models": [
            "A_champion_baseline",
            "B_linear_alpha_005",
            "C_linear_alpha_015_diagnostic",
            "D_linear_alpha_star",
            "E_linear_alpha_shrunk",
            "F_monotonic_cubic_spline",
            "G_isotonic_regression",
            "H_piecewise_linear",
            "I_low_capacity_gam",
            "J_bilinear_2d_surface",
            "K_piecewise_plus_orthogonal",
            "L_random_correction_control",
            "M_shuffled_correction_control",
            "N_permuted_pairwise_control"
        ],
        "zero_anchor_constraint": "g(0) = 0 strictly enforced",
        "sign_conservation": "sign(g(p)) = sign(p) enforced where applicable",
        "benchmark_contract": {
            "n_benchmark": 976,
            "n_complexes": 93,
            "sst_frozen": 1444.0118,
            "working_champion_sse": 1072.8873,
            "working_champion_r2": 0.257009
        },
        "random_seeds": [11, 22, 33, 44, 55],
        "primary_seed": 42,
        "file_hashes": file_hashes
    }

    freeze_path = "results/stage23/STAGE23_FROZEN_CONFIG.json"
    with open(freeze_path, "w") as fp:
        json.dump(frozen_config, fp, indent=2)

    print(f"Stage 23 configuration frozen and locked in: {freeze_path}")
    print(f"  Selected Primary Model : {best_model_key}")
    print(f"  OOF Optimal alpha*     : {lin_opt['alpha_star']:.6f}")
    print("=" * 80)

if __name__ == "__main__":
    main()
