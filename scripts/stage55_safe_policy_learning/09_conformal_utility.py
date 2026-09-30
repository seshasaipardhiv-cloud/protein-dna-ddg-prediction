"""
Stage 55 - Step 09: Split-Conformal Calibration for Utility
Computes fold-isolated split-conformal calibration on residual errors:
  - Nonconformity scores alpha_i = |e_{54,i} - mu_ens(x_i)|
  - Calibrated conformal quantile q_conformal (60% coverage)
  - Directionally safe residual bounds mu_safe(x)
  - Conformal Lower Confidence Bounds on utility:
      LCB_U(x, a) = 2 * a * mu_safe(x) - a^2
Produces:
  - results/stage55/stage55_conformal_utility.csv
  - results/stage55/stage55_conformal_utility.npz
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


def run_conformal_utility(coverage=0.60):
    print("=" * 80)
    print("STAGE 55 - STEP 09: SPLIT-CONFORMAL CALIBRATION FOR UTILITY")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    mu_ens = u_models["mu_Model H (Top Ensemble Ridge+Huber+Op)"]

    uncert_data = np.load(STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz", allow_pickle=True)
    sigma_e = uncert_data["sigma_e"]
    action_grid = STANDARD_ACTION_GRID

    N = len(mutation_ids)
    unique_folds = np.unique(folds)

    # 2. Conformal calibration on training folds
    mu_safe = np.zeros(N, dtype=np.float64)
    q_conformal_list = []

    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        # Residual nonconformity: |e - mu| / sigma_e
        tr_errors = np.abs(e_s54[tr_idx] - mu_ens[tr_idx])
        tr_scores = tr_errors / (sigma_e[tr_idx] + 1e-4)

        # Quantile at coverage target
        q_conf = float(np.percentile(tr_scores, coverage * 100))
        q_conformal_list.append(q_conf)

        # Compute safe bound on validation fold:
        val_mu = mu_ens[val_idx]
        val_sig = sigma_e[val_idx]
        val_safe = np.zeros_like(val_mu)

        pos_mask = (val_mu > 0)
        neg_mask = (val_mu < 0)

        # Shrinkage by calibrated uncertainty
        val_safe[pos_mask] = np.maximum(0.0, val_mu[pos_mask] - 0.25 * q_conf * val_sig[pos_mask])
        val_safe[neg_mask] = np.minimum(0.0, val_mu[neg_mask] + 0.25 * q_conf * val_sig[neg_mask])

        mu_safe[val_idx] = val_safe

    mean_q_conf = float(np.mean(q_conformal_list))
    print(f"Mean Conformal Calibrated Quantile q_conf ({coverage*100:.0f}% coverage): {mean_q_conf:.4f}")
    print(f"Nonzero mu_safe count: {np.sum(mu_safe != 0.0)}/{N} ({np.mean(mu_safe != 0.0)*100:.1f}%)")

    # 3. Derive Conformal Lower Confidence Bound on Utility:
    # LCB_U(x, a) = 2 * a * mu_safe(x) - a^2 (if sign(a) == sign(mu_safe), else -1e6)
    conformal_lcb = np.full((N, len(action_grid)), -1e6, dtype=np.float64)
    zero_idx = np.where(action_grid == 0.0)[0][0]
    conformal_lcb[:, zero_idx] = 0.0

    for j, a in enumerate(action_grid):
        if a == 0.0:
            continue
        # Eligible if sign matches mu_safe
        sign_match = (np.sign(a) == np.sign(mu_safe)) & (mu_safe != 0.0)
        lcb_val = 2.0 * a * mu_safe - (a ** 2)
        conformal_lcb[sign_match, j] = lcb_val[sign_match]

    # 4. Create tabular summary
    col_names = [f"LCB_U_{a:+.4f}" for a in action_grid]
    df_lcb = pd.DataFrame(conformal_lcb, columns=col_names)
    df_lcb.insert(0, "fold", folds)
    df_lcb.insert(0, "complex_id", complex_ids)
    df_lcb.insert(0, "mutation_id", mutation_ids)
    df_lcb.insert(3, "mu_safe", mu_safe)

    csv_path = STAGE55_RESULTS_DIR / "stage55_conformal_utility.csv"
    df_lcb.to_csv(csv_path, index=False)
    print(f"Saved conformal utility bounds to {csv_path}")

    # 5. Save numpy arrays
    npz_path = STAGE55_RESULTS_DIR / "stage55_conformal_utility.npz"
    np.savez_compressed(
        npz_path,
        conformal_lcb=conformal_lcb,
        mu_safe=mu_safe,
        q_conformal_list=q_conformal_list,
        mean_q_conf=mean_q_conf,
        action_grid=action_grid
    )
    print(f"Saved conformal utility archive to {npz_path}")

    non_zero_actions = (action_grid != 0.0)
    any_pos_lcb = np.any(conformal_lcb[:, non_zero_actions] > 0, axis=1)
    print(f"Mutations with at least one action having LCB_U > 0: {np.sum(any_pos_lcb)}/{N} ({np.mean(any_pos_lcb)*100:.1f}%)")


if __name__ == "__main__":
    run_conformal_utility()
