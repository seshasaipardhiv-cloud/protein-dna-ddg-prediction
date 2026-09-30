"""
Stage 55 - Step 08: Train Uncertainty Model for Utility
Estimates action-dependent utility uncertainty:
  sigma_U(x, a) = 2 * |a| * sigma_e(x)
where sigma_e(x) captures:
  - Cross-complex residual dispersion
  - Model ensemble disagreement
  - Out-of-distribution distance
Produces:
  - results/stage55/stage55_uncertainty_model.npz
"""

import sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID
)
from src.models.stage55.utility import compute_action_uncertainty


def run_train_uncertainty_model():
    print("=" * 80)
    print("STAGE 55 - STEP 08: TRAIN UTILITY UNCERTAINTY MODEL")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    cids_tr = dev_data["complex_ids"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    mu_ridge = u_models["mu_Model B (Robust Linear Ridge)"]
    mu_huber = u_models["mu_Model C (Huber Utility)"]
    mu_op = u_models["mu_Model G (Hierarchical Operator)"]

    action_grid = STANDARD_ACTION_GRID
    N = len(e_s54)
    unique_folds = np.unique(folds)

    # 2. Estimate base residual uncertainty sigma_e(x)
    # Component 1: Ensemble disagreement between independent models
    model_stack = np.column_stack([mu_ridge, mu_huber, mu_op])
    ensemble_std = np.std(model_stack, axis=1)

    # Component 2: Cross-complex local residual dispersion
    local_dispersion = np.zeros(N, dtype=np.float64)
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        # Compute nearest cross-complex neighbours dispersion
        for i in np.where(val_idx)[0]:
            cid = cids_tr[i]
            diff_cid_mask = tr_idx & (cids_tr != cid)
            dists = np.sum((X_tr[diff_cid_mask] - X_tr[i]) ** 2, axis=1)
            k_nn = min(15, len(dists))
            nn_idx = np.argpartition(dists, k_nn - 1)[:k_nn]
            local_dispersion[i] = np.std(e_s54[diff_cid_mask][nn_idx])

    # Component 3: Global residual std floor
    global_floor = float(np.std(e_s54))

    # Composite conservative estimation uncertainty sigma_mu(x)
    # Uses ensemble disagreement + standard error of local cross-complex neighbours
    k_nn = 15
    sigma_mu = ensemble_std + (local_dispersion / np.sqrt(k_nn)) + 0.02
    sigma_mu = np.maximum(sigma_mu, 0.05)

    # 3. Action-dependent utility uncertainty
    # sigma_U(x, a) = 2 * |a| * sigma_mu(x)
    sigma_U = compute_action_uncertainty(sigma_mu, action_grid)

    print(f"Estimator Uncertainty sigma_mu: Mean={np.mean(sigma_mu):.4f}, Median={np.median(sigma_mu):.4f}, Max={np.max(sigma_mu):.4f}")
    print(f"Utility Uncertainty sigma_U shape: {sigma_U.shape}")

    # 4. Save numpy archive
    npz_path = STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz"
    np.savez_compressed(
        npz_path,
        sigma_e=sigma_mu,
        sigma_mu=sigma_mu,
        sigma_U=sigma_U,
        action_grid=action_grid
    )
    print(f"Saved uncertainty archive to {npz_path}")


if __name__ == "__main__":
    run_train_uncertainty_model()
