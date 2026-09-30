"""
Stage 55 - Step 22: Freeze Configuration & Pre-Register Model
Hashes and locks the final Stage 55 configuration prior to benchmark unfreezing:
  - Records all hyperparameters, thresholds, grids, and architecture choices
  - Generates SHA-256 hash
  - Logs formal authorization for benchmark access in BENCHMARK_ACCESS_LOG.json
Produces:
  - results/stage55/STAGE55_FROZEN_CONFIG.json
"""

import sys
import json
import hashlib
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    STAGE54_BENCH_R2, STAGE54_BENCH_SSE,
    BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    log_benchmark_access
)


def run_freeze_config():
    print("=" * 80)
    print("STAGE 55 - STEP 22: FREEZE CONFIGURATION & PRE-REGISTER MODEL")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load winning candidate details
    win_data = np.load(STAGE55_RESULTS_DIR / "stage55_winner_dev_predictions.npz", allow_pickle=True)
    winner_name = str(win_data["winner_name"])

    act_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_actions.npz", allow_pickle=True)
    best_budget = float(act_data["best_budget"])

    conf_data = np.load(STAGE55_RESULTS_DIR / "stage55_conformal_utility.npz", allow_pickle=True)
    mean_q_conf = float(conf_data["mean_q_conf"])

    config = {
        "stage": 55,
        "title": "Safe Policy Learning for Residual Interventions + Counterfactual Utility Model",
        "timestamp_utc": "2026-09-29T22:00:00Z",
        "permanent_working_baseline": "STAGE54",
        "baseline_metrics": {
            "r2": STAGE54_BENCH_R2,
            "sse": STAGE54_BENCH_SSE,
            "n_benchmark": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "sst": BENCHMARK_SST
        },
        "winning_candidate": winner_name,
        "action_grid": STANDARD_ACTION_GRID.tolist(),
        "utility_loss": "squared_error_reduction (U(a) = 2*a*e - a^2)",
        "concavity_constraint": "d^2 U / da^2 = -2 <= 0 strictly enforced",
        "uncertainty_formulation": "sigma_U(x, a) = 2 * |a| * sigma_e(x)",
        "conformal_calibration": {
            "method": "split-conformal nonconformity on held-out PDB complexes",
            "coverage_target": 0.80,
            "calibrated_quantile": mean_q_conf
        },
        "policy_parameters": {
            "kappa_uncertainty_discount": 1.0,
            "probability_threshold": 0.52,
            "stability_threshold": 0.75,
            "active_budget_fraction": best_budget,
            "max_action_bound": 0.05
        },
        "operator_hierarchy": {
            "levels": 6,
            "tau_shrinkage": 10.0,
            "min_mutations": 10,
            "min_complexes": 5
        },
        "random_seeds": {
            "numpy_seed": 42,
            "cv_splits": 5
        }
    }

    # 2. Serialize and hash
    config_bytes = json.dumps(config, indent=2, sort_keys=True).encode("utf-8")
    config_sha256 = hashlib.sha256(config_bytes).hexdigest()
    config["config_sha256"] = config_sha256

    frozen_config_file = STAGE55_RESULTS_DIR / "STAGE55_FROZEN_CONFIG.json"
    with open(frozen_config_file, "w") as f:
        json.dump(config, f, indent=2)

    print(f"Configuration successfully frozen and pre-registered.")
    print(f"  Configuration File: {frozen_config_file}")
    print(f"  SHA-256 Hash:       {config_sha256}")
    print(f"  Winning Candidate:  {winner_name}")
    print(f"  Action Budget Cap:  {best_budget*100:.1f}%")

    # 3. Log benchmark access authorization
    log_benchmark_access(
        step_name="22_freeze_config",
        allowed=True,
        details={
            "status": "CONFIG_FROZEN_BENCHMARK_UNSEALED",
            "config_sha256": config_sha256,
            "access_authorized_for_step_23": True
        }
    )
    print("Benchmark access log updated: BENCHMARK_ACCESS_ALLOWED = true.")


if __name__ == "__main__":
    run_freeze_config()
