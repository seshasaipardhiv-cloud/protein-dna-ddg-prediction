"""
Stage 55 - Step 13: Two-Policy Consensus Integration
Combines:
  - Policy 1: Expected Safe Utility Maximizer
  - Policy 2: Probability-of-Improvement Maximizer
Enforces consensus: both policies must agree on intervention sign and positive expectation.
Otherwise, the model safely abstains (action = 0).
Produces:
  - results/stage55/stage55_policy_consensus.csv
  - results/stage55/stage55_policy_consensus.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID
)


def run_policy_consensus():
    print("=" * 80)
    print("STAGE 55 - STEP 13: TWO-POLICY CONSENSUS INTEGRATION")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    folds = dev_data["folds"]

    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    U_pred = u_models["U_Model H (Top Ensemble Ridge+Huber+Op)"]

    uncert_data = np.load(STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz", allow_pickle=True)
    sigma_U = uncert_data["sigma_U"]

    prob_data = np.load(STAGE55_RESULTS_DIR / "stage55_improvement_probability.npz", allow_pickle=True)
    P_imp = prob_data["oof_prob_matrix"]

    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]

    # Policy 1: Conservative Expected Utility (kappa = 1.0)
    U_safe = U_pred - 1.0 * sigma_U
    U_safe[:, zero_idx] = 0.0
    pol1_idx = np.argmax(U_safe, axis=1)
    pol1_actions = action_grid[pol1_idx]
    pol1_actions[np.max(U_safe, axis=1) <= 0.0] = 0.0

    # Policy 2: Maximum Improvement Probability (above threshold 0.52)
    P_adj = np.copy(P_imp)
    P_adj[:, zero_idx] = 0.50
    pol2_idx = np.argmax(P_adj, axis=1)
    pol2_actions = action_grid[pol2_idx]
    pol2_actions[np.max(P_adj, axis=1) < 0.52] = 0.0

    # Consensus Rule: Agree on sign
    sign1 = np.sign(pol1_actions)
    sign2 = np.sign(pol2_actions)
    consensus_mask = (sign1 == sign2) & (sign1 != 0.0)

    # Consensus action: conservative choice of magnitude
    consensus_actions = np.zeros(len(mutation_ids), dtype=np.float64)
    for i in np.where(consensus_mask)[0]:
        # Choose smaller magnitude action for safety
        if abs(pol1_actions[i]) <= abs(pol2_actions[i]):
            consensus_actions[i] = pol1_actions[i]
        else:
            consensus_actions[i] = pol2_actions[i]

    print(f"Policy 1 Active: {np.sum(pol1_actions != 0.0)}/{len(mutation_ids)} ({np.mean(pol1_actions != 0.0)*100:.1f}%)")
    print(f"Policy 2 Active: {np.sum(pol2_actions != 0.0)}/{len(mutation_ids)} ({np.mean(pol2_actions != 0.0)*100:.1f}%)")
    print(f"Consensus Active: {np.sum(consensus_actions != 0.0)}/{len(mutation_ids)} ({np.mean(consensus_actions != 0.0)*100:.1f}%)")

    # Save summary
    df_cons = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "pol1_action": pol1_actions,
        "pol2_action": pol2_actions,
        "consensus_action": consensus_actions,
        "fold": folds
    })
    csv_path = STAGE55_RESULTS_DIR / "stage55_policy_consensus.csv"
    df_cons.to_csv(csv_path, index=False)
    print(f"Saved consensus actions to {csv_path}")

    npz_path = STAGE55_RESULTS_DIR / "stage55_policy_consensus.npz"
    np.savez_compressed(
        npz_path,
        pol1_actions=pol1_actions,
        pol2_actions=pol2_actions,
        consensus_actions=consensus_actions
    )
    print(f"Saved consensus archive to {npz_path}")


if __name__ == "__main__":
    run_policy_consensus()
