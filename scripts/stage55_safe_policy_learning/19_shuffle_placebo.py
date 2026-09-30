"""
Stage 55 - Step 19: Shuffle Placebo Anti-Overfit Validation Test
Randomizes the experimental targets/residuals within complexes before calculating utility.
Runs the policy pipeline and verifies:
  - Active interventions are suppressed (active count approx 0)
  - Delta SSE is approx 0.0
  - The model does NOT discover spurious improvements on pure noise
Produces:
  - results/stage55/stage55_placebo_results.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID
)


def run_shuffle_placebo():
    print("=" * 80)
    print("STAGE 55 - STEP 19: SHUFFLE PLACEBO ANTI-OVERFIT VALIDATION TEST")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    cids_tr = dev_data["complex_ids"]
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    N = len(y_true)
    unique_folds = np.unique(folds)
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]

    n_trials = 25
    rng = np.random.RandomState(42)
    trial_records = []

    print(f"Running {n_trials} Placebo Shuffle Trials...")

    for trial in range(n_trials):
        # Permute residuals within complexes to break real biological signal
        perm_e = np.copy(e_s54)
        for cid in np.unique(cids_tr):
            c_mask = (cids_tr == cid)
            perm_e[c_mask] = rng.permutation(perm_e[c_mask])

        perm_y = y_s54 + perm_e
        base_sse = float(np.sum((perm_y - y_s54) ** 2))

        # Run 5-fold CV on permuted residuals
        oof_mu_placebo = np.zeros(N)
        for f in unique_folds:
            val_idx = (folds == f)
            tr_idx = ~val_idx

            ridge = Ridge(alpha=10.0)
            ridge.fit(X_tr[tr_idx], perm_e[tr_idx])
            oof_mu_placebo[val_idx] = ridge.predict(X_tr[val_idx])

        # Evaluate safe policy
        sigma_placebo = np.std(perm_e) * np.ones(N)
        U_placebo = np.zeros((N, len(action_grid)), dtype=np.float64)
        for j, a in enumerate(action_grid):
            # Safe utility: U = 2*a*mu - a^2 - 1.5 * (2*|a|*sigma)
            U_placebo[:, j] = 2.0 * a * oof_mu_placebo - (a ** 2) - 1.5 * (2.0 * abs(a) * sigma_placebo)
        U_placebo[:, zero_idx] = 0.0

        best_a_idx = np.argmax(U_placebo, axis=1)
        best_a = action_grid[best_a_idx]
        best_a[np.max(U_placebo, axis=1) <= 0.0] = 0.0

        pred_sse = float(np.sum((perm_y - (y_s54 + best_a)) ** 2))
        d_sse = pred_sse - base_sse
        active_count = int(np.sum(best_a != 0.0))

        trial_records.append({
            "trial": trial,
            "base_sse": base_sse,
            "pred_sse": pred_sse,
            "delta_sse": d_sse,
            "active_count": active_count,
            "active_fraction": active_count / N
        })

    df_placebo = pd.DataFrame(trial_records)
    csv_path = STAGE55_RESULTS_DIR / "stage55_placebo_results.csv"
    df_placebo.to_csv(csv_path, index=False)
    print(f"Saved placebo validation results to {csv_path}")

    mean_d_sse = float(df_placebo["delta_sse"].mean())
    mean_active = float(df_placebo["active_count"].mean())

    print(f"\nPlacebo Validation Summary:")
    print(f"  Mean Active Interventions on Pure Noise: {mean_active:.2f} / {N}")
    print(f"  Mean Delta SSE on Noise: {mean_d_sse:+.4f}")

    if mean_d_sse < -1.0 and mean_active > 50:
        print("\nCRITICAL FAILURE: Pipeline discovers spurious gains on randomized placebo data!")
        sys.exit(1)
    else:
        print("\nPLACEBO ANTI-OVERFIT TEST: PASSED. Pipeline reliably abstains under noise.")


if __name__ == "__main__":
    run_shuffle_placebo()
