"""
Stage 55 - Step 15: Learned Action Budget Tuning
Evaluates maximum active fraction caps on development CV:
  Budgets: [0.5%, 1.0%, 2.0%, 3.0%, 5.0%, 7.5%, 10.0%, 15.0%, 20.0%]
Selects the minimal safe budget that optimizes development SSE reduction.
Produces:
  - results/stage55/stage55_action_budget_tuning.csv
  - results/stage55/stage55_policy_actions.csv
  - results/stage55/stage55_policy_actions.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, compute_dev_r2
)

BUDGET_GRID = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20]


def run_action_budget():
    print("=" * 80)
    print("STAGE 55 - STEP 15: LEARNED ACTION BUDGET TUNING")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    stab_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_stability.npz", allow_pickle=True)
    stable_actions = stab_data["stable_actions"]

    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    U_ens = u_models["U_Model H (Top Ensemble Ridge+Huber+Op)"]

    uncert_data = np.load(STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz", allow_pickle=True)
    sigma_U = uncert_data["sigma_U"]

    base_sse = float(np.sum((y_true - y_s54) ** 2))
    N = len(y_true)

    # Expected utility score for ranking
    u_scores = np.max(U_ens - sigma_U, axis=1)

    tuning_records = []
    best_budget = None
    best_sse = float("inf")
    best_budget_actions = None

    print(f"{'Budget':>8} | {'Max Active':>10} | {'Act Active':>10} | {'SSE':>10} | {'dSSE':>10} | {'Dev R2':>8}")
    print("-" * 70)

    for budget in BUDGET_GRID:
        max_active = int(np.floor(N * budget))
        cand_actions = np.copy(stable_actions)
        active_idx = np.where(cand_actions != 0.0)[0]

        if len(active_idx) > max_active:
            sub_scores = u_scores[active_idx]
            rank_idx = np.argsort(-sub_scores)
            keep_idx = active_idx[rank_idx[:max_active]]
            prune_idx = active_idx[rank_idx[max_active:]]
            cand_actions[prune_idx] = 0.0

        act_active = int(np.sum(cand_actions != 0.0))
        y_pred = y_s54 + cand_actions
        sse = float(np.sum((y_true - y_pred) ** 2))
        d_sse = sse - base_sse
        r2 = compute_dev_r2(y_true, y_pred)

        tuning_records.append({
            "budget_fraction": budget,
            "max_active": max_active,
            "actual_active": act_active,
            "sse": sse,
            "delta_sse": d_sse,
            "dev_r2": r2
        })

        print(f"{budget*100:7.1f}% | {max_active:10d} | {act_active:10d} | {sse:10.4f} | {d_sse:+10.4f} | {r2:8.4f}")

        if sse < best_sse:
            best_sse = sse
            best_budget = budget
            best_budget_actions = cand_actions

    # Save tuning csv
    df_tune = pd.DataFrame(tuning_records)
    csv_tune = STAGE55_RESULTS_DIR / "stage55_action_budget_tuning.csv"
    df_tune.to_csv(csv_tune, index=False)
    print(f"\nSaved budget tuning to {csv_tune}")

    # Save selected policy actions
    df_actions = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "y_true": y_true,
        "y_stage54": y_s54,
        "policy_action": best_budget_actions,
        "y_stage55_dev": y_s54 + best_budget_actions,
        "fold": folds
    })
    csv_act = STAGE55_RESULTS_DIR / "stage55_policy_actions.csv"
    df_actions.to_csv(csv_act, index=False)
    print(f"Saved policy actions to {csv_act}")

    npz_act = STAGE55_RESULTS_DIR / "stage55_policy_actions.npz"
    np.savez_compressed(
        npz_act,
        policy_actions=best_budget_actions,
        best_budget=best_budget,
        best_sse=best_sse
    )
    print(f"Saved policy actions archive to {npz_act}")
    print(f"Selected Optimal Action Budget: {best_budget*100:.1f}% (Active count: {np.sum(best_budget_actions != 0.0)})")


if __name__ == "__main__":
    run_action_budget()
