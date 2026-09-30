"""
Stage 52 - Step 19: Freeze Configuration & Pre-Register Model
Freezes the single winning candidate architecture, expert set, hyperparameters,
and weights into STAGE52_FROZEN_CONFIG.json with SHA256 integrity hash.
Sets BENCHMARK_FROZEN = true.
Exports results/stage52/stage52_stack_weights.csv.
"""

import sys
import json
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import (
    STAGE52_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    TRAINING_N, TRAINING_N_COMPLEXES, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    TARGET_R2, TARGET_SSE
)


def run_freeze_config():
    print("=" * 80)
    print("STAGE 52 - STEP 19: FREEZE CONFIGURATION & PRE-REGISTER PROMOTION")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load winner from candidate competition
    comp_file = STAGE52_RESULTS_DIR / "stage52_candidate_competition.json"
    if not comp_file.exists():
        raise RuntimeError(f"Missing {comp_file}. Run Step 18 first.")

    with open(comp_file) as f:
        comp_data = json.load(f)

    winner_id = comp_data["winner_candidate_id"]
    winner_details = comp_data["winner_details"]
    winner_model = comp_data["winner_model_family"]

    print(f"  Selected Winner for Freeze: [{winner_id}] ({winner_model})")

    # 2. Fit final weights on all development pool (N=1180)
    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]

    active_indices = [j for j in range(len(expert_names)) if np.std(C_oof[:, j]) > 1e-6]
    active_names = [expert_names[j] for j in active_indices]
    C_active = C_oof[:, active_indices]

    # Use winning architecture and hyperparameter
    # If winner is Ridge / Bounded / Covariance / Gate
    if "selected_lambdas" in winner_details:
        chosen_lambda = float(np.median(winner_details["selected_lambdas"]))
    elif "best_l2_reg" in winner_details:
        chosen_lambda = float(winner_details["best_l2_reg"])
    elif "selected_caps" in winner_details:
        chosen_lambda = float(np.median(winner_details["selected_caps"]))
    else:
        chosen_lambda = 100.0

    final_model = Ridge(alpha=chosen_lambda, fit_intercept=False)
    final_model.fit(C_active, e41)
    final_weights = final_model.coef_

    # Export weights dataframe
    df_weights = pd.DataFrame({
        "expert": active_names,
        "final_weight": final_weights,
        "mean_oof_weight": [winner_details.get("mean_weights", {}).get(n, 0.0) for n in active_names]
    })
    weights_csv = STAGE52_RESULTS_DIR / "stage52_stack_weights.csv"
    df_weights.to_csv(weights_csv, index=False)
    print(f"  [SAVED] {weights_csv}")

    # 3. Build Pre-Registered Frozen Configuration
    config_dict = {
        "stage": "Stage52",
        "title": "OOF Residual Signal Census + Orthogonal Multi-Expert Stack",
        "BENCHMARK_FROZEN": True,
        "winning_candidate": {
            "candidate_id": winner_id,
            "model_family": winner_model,
            "regularization_param": chosen_lambda,
            "expert_set": active_names,
            "final_weights": dict(zip(active_names, final_weights.tolist())),
            "development_oof_sse": comp_data["winner_oof_sse"],
            "development_delta_sse": comp_data["winner_delta_sse"]
        },
        "governance": {
            "permanent_validated_champion": STAGE41_CHAMPION,
            "provisional_champion": STAGE47_WORKING_CHAMPION,
            "targets": {
                "target_r2": TARGET_R2,
                "target_sse": TARGET_SSE
            }
        },
        "benchmark_contract": {
            "N": BENCHMARK_N,
            "complexes": BENCHMARK_N_COMPLEXES,
            "SST": BENCHMARK_SST
        },
        "random_seed": 42
    }

    # Hash the config dictionary (excluding config_hash)
    config_str = json.dumps(config_dict, sort_keys=True)
    cfg_hash = hashlib.sha256(config_str.encode("utf-8")).hexdigest()
    config_dict["config_hash"] = cfg_hash

    out_cfg = STAGE52_RESULTS_DIR / "STAGE52_FROZEN_CONFIG.json"
    with open(out_cfg, "w") as f:
        json.dump(config_dict, f, indent=2)

    print(f"  [SAVED] {out_cfg}")
    print(f"  Configuration Hash: SHA256:{cfg_hash}")
    print(f"  BENCHMARK_FROZEN = {config_dict['BENCHMARK_FROZEN']}")
    print("=" * 80)


if __name__ == "__main__":
    run_freeze_config()
