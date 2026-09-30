"""
Stage 55 - Step 20: Uncertainty Stress Test
Artificially inflates utility uncertainty sigma_U by multipliers [1.0, 1.25, 1.5, 2.0, 3.0]:
  - Verifies that active intervention fraction monotonically decreases
  - Guarantees risk-averse behavior under high uncertainty
Produces:
  - results/stage55/stage55_uncertainty_stress.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID,
    compute_dev_r2
)


def run_uncertainty_stress_test():
    print("=" * 80)
    print("STAGE 55 - STEP 20: UNCERTAINTY STRESS TEST")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]

    u_models = np.load(STAGE55_RESULTS_DIR / "stage55_utility_models.npz", allow_pickle=True)
    U_ens = u_models["U_Model H (Top Ensemble Ridge+Huber+Op)"]

    uncert_data = np.load(STAGE55_RESULTS_DIR / "stage55_uncertainty_model.npz", allow_pickle=True)
    sigma_U = uncert_data["sigma_U"]

    base_sse = float(np.sum((y_true - y_s54) ** 2))
    N = len(y_true)
    action_grid = STANDARD_ACTION_GRID
    zero_idx = np.where(action_grid == 0.0)[0][0]

    multipliers = [1.0, 1.25, 1.5, 2.0, 3.0]
    records = []

    print(f"{'Multiplier':>12} | {'Active Count':>14} | {'Active %':>10} | {'SSE':>10} | {'Delta SSE':>10}")
    print("-" * 65)

    last_active = float("inf")
    monotonic = True

    for m in multipliers:
        # Scaled conservative utility: U_safe = U_pred - (m * sigma_U)
        u_scaled = U_ens - (m * sigma_U)
        u_scaled[:, zero_idx] = 0.0

        best_a_idx = np.argmax(u_scaled, axis=1)
        best_a = action_grid[best_a_idx]
        best_a[np.max(u_scaled, axis=1) <= 0.0] = 0.0

        act_count = int(np.sum(best_a != 0.0))
        act_pct = (act_count / N) * 100.0
        y_pred = y_s54 + best_a
        sse = float(np.sum((y_true - y_pred) ** 2))
        d_sse = sse - base_sse

        records.append({
            "uncertainty_multiplier": m,
            "active_count": act_count,
            "active_percentage": act_pct,
            "sse": sse,
            "delta_sse": d_sse
        })

        print(f"{m:12.2f}x | {act_count:14d} | {act_pct:9.2f}% | {sse:10.4f} | {d_sse:+10.4f}")

        if act_count > last_active:
            monotonic = False
        last_active = act_count

    df_stress = pd.DataFrame(records)
    csv_path = STAGE55_RESULTS_DIR / "stage55_uncertainty_stress.csv"
    df_stress.to_csv(csv_path, index=False)
    print(f"\nSaved uncertainty stress test results to {csv_path}")

    if not monotonic:
        print("\nCRITICAL FAILURE: Active fraction did not monotonically decrease with uncertainty!")
        sys.exit(1)
    else:
        print("\nUNCERTAINTY STRESS TEST: PASSED. Active fraction decreases monotonically as uncertainty increases.")


if __name__ == "__main__":
    run_uncertainty_stress_test()
