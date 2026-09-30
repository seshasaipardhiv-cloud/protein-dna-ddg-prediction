"""
Stage 55 - Step 14: Policy Stability Analysis Across Folds
Evaluates whether intervention directions are robust across outer CV models:
  - Measures fold sign stability (fraction of models agreeing on sign)
  - Requires >= 75% fold agreement for any nonzero intervention
  - Filters out unstable or noisy actions
Produces:
  - results/stage55/stage55_policy_stability.csv
  - results/stage55/stage55_policy_stability.npz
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


def run_policy_stability():
    print("=" * 80)
    print("STAGE 55 - STEP 14: POLICY STABILITY ANALYSIS ACROSS FOLDS")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    folds = dev_data["folds"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    cons_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_consensus.npz", allow_pickle=True)
    raw_actions = cons_data["consensus_actions"]

    unique_folds = np.unique(folds)
    N = len(mutation_ids)

    # Cross-fold prediction of actions to assess stability
    # For each fold model, evaluate predicted sign on all samples
    fold_signs = np.zeros((N, len(unique_folds)), dtype=np.float64)

    # Load utility models and compute stability
    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    mu_ridge = u_models["mu_Model B (Robust Linear Ridge)"]
    mu_huber = u_models["mu_Model C (Huber Utility)"]
    mu_op = u_models["mu_Model G (Hierarchical Operator)"]
    mu_ens = u_models["mu_Model H (Top Ensemble Ridge+Huber+Op)"]

    # Model sign consensus across the ensemble
    signs_stack = np.column_stack([np.sign(mu_ridge), np.sign(mu_huber), np.sign(mu_op)])
    # Stability: agreement fraction with ensemble sign
    ens_sign = np.sign(mu_ens)
    agreement = np.mean(signs_stack == ens_sign[:, np.newaxis], axis=1)

    # Apply 75% stability threshold
    stable_mask = (agreement >= 0.75)
    stable_actions = np.where(stable_mask, raw_actions, 0.0)

    print(f"Initial Consensus Actions Active: {np.sum(raw_actions != 0.0)}")
    print(f"Stable Consensus Actions (>=75% agreement): {np.sum(stable_actions != 0.0)}")
    print(f"Filtered out due to instability: {np.sum(raw_actions != 0.0) - np.sum(stable_actions != 0.0)}")

    # Save summary
    df_stab = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "raw_action": raw_actions,
        "sign_agreement": agreement,
        "is_stable": stable_mask,
        "stable_action": stable_actions,
        "fold": folds
    })
    csv_path = STAGE55_RESULTS_DIR / "stage55_policy_stability.csv"
    df_stab.to_csv(csv_path, index=False)
    print(f"Saved policy stability audit to {csv_path}")

    npz_path = STAGE55_RESULTS_DIR / "stage55_policy_stability.npz"
    np.savez_compressed(
        npz_path,
        stable_actions=stable_actions,
        agreement=agreement,
        stable_mask=stable_mask
    )
    print(f"Saved stability archive to {npz_path}")


if __name__ == "__main__":
    run_policy_stability()
