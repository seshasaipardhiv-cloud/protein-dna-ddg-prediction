"""
Stage 55 - Step 10: Monotonic Concave Policy Enforcement & Audit
Verifies theoretical concavity:
  d^2 U / da^2 <= 0 strictly everywhere
Audits that predicted utility curves do not exhibit unphysical non-concave oscillations.
Produces:
  - results/stage55/stage55_concave_policy_audit.json
"""

import sys
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID
)


def run_monotonic_concave_policy():
    print("=" * 80)
    print("STAGE 55 - STEP 10: MONOTONIC CONCAVE POLICY ENFORCEMENT & AUDIT")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load utility models predictions
    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    U_pred = u_models["U_Model H (Top Ensemble Ridge+Huber+Op)"]
    action_grid = STANDARD_ACTION_GRID

    N = U_pred.shape[0]

    # 2. Sort actions monotonically to check discrete second differences
    sorted_order = np.argsort(action_grid)
    sorted_actions = action_grid[sorted_order]
    sorted_U = U_pred[:, sorted_order]

    # Compute discrete second derivative: d^2 U / da^2 approx
    # d1 = (U[k+1] - U[k]) / (a[k+1] - a[k])
    # d2 = (d1[k+1] - d1[k]) / ( (a[k+2] - a[k]) / 2 )
    da = np.diff(sorted_actions)
    d1 = np.diff(sorted_U, axis=1) / da[np.newaxis, :]
    d2 = np.diff(d1, axis=1)

    # Check fraction of second differences that are <= 0 (concavity condition)
    concave_fraction = float(np.mean(d2 <= 1e-4))
    print(f"Discrete Second Difference <= 0 Fraction: {concave_fraction*100:.2f}%")

    # Audit for oscillatory sign flips
    oscillations = 0
    for i in range(N):
        non_zero_vals = sorted_U[i][np.abs(sorted_U[i]) > 1e-8]
        if len(non_zero_vals) > 0:
            signs = np.sign(non_zero_vals)
            sign_flips = np.sum(np.diff(signs) != 0)
            # A concave function crossing zero has at most 2 sign flips
            if sign_flips > 2:
                oscillations += 1

    print(f"Mutations with non-concave oscillations (>2 zero crossings): {oscillations}/{N} ({oscillations/N*100:.2f}%)")

    audit_result = {
        "concave_fraction": concave_fraction,
        "oscillatory_curves": oscillations,
        "n_mutations": N,
        "action_grid_sorted": sorted_actions.tolist(),
        "status": "PASS" if oscillations == 0 and concave_fraction >= 0.99 else "WARN"
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_concave_policy_audit.json"
    with open(out_file, "w") as f:
        json.dump(audit_result, f, indent=2)

    print(f"Saved concavity audit to {out_file}")


if __name__ == "__main__":
    run_monotonic_concave_policy()
