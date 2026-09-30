"""
Stage 55 - Step 21: Action Reversal Test
Reverses all chosen policy intervention signs: a -> -a.
Verifies that:
  - Reversing intervention directions degrades squared error (Delta SSE > 0)
  - The model has identified true directional biological signal rather than symmetric variance
Produces:
  - results/stage55/stage55_action_reversal.csv
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, compute_metrics, compute_dev_r2
)


def run_action_reversal_test():
    print("=" * 80)
    print("STAGE 55 - STEP 21: ACTION REVERSAL TEST")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    y_true = dev_data["y_true"]
    y_s54 = dev_data["y_stage54"]

    act_data = np.load(STAGE55_RESULTS_DIR / "stage55_policy_actions.npz", allow_pickle=True)
    policy_actions = act_data["policy_actions"]

    base_sse = float(np.sum((y_true - y_s54) ** 2))
    base_dev_r2 = compute_dev_r2(y_true, y_s54)

    # Normal policy predictions
    y_pred_normal = y_s54 + policy_actions
    m_norm = compute_metrics(y_true, y_pred_normal)
    d_sse_norm = m_norm["sse"] - base_sse

    # Reversed policy predictions: a -> -a
    reversed_actions = -policy_actions
    y_pred_reversed = y_s54 + reversed_actions
    m_rev = compute_metrics(y_true, y_pred_reversed)
    d_sse_rev = m_rev["sse"] - base_sse

    print(f"Stage 54 Development Baseline SSE: {base_sse:.4f}")
    print(f"Normal Policy SSE:                 {m_norm['sse']:.4f} (dSSE: {d_sse_norm:+.4f})")
    print(f"Reversed Policy SSE (a -> -a):     {m_rev['sse']:.4f} (dSSE: {d_sse_rev:+.4f})")

    records = [
        {
            "configuration": "Stage 54 Baseline (a=0)",
            "sse": base_sse,
            "delta_sse": 0.0,
            "dev_r2": base_dev_r2,
            "active_count": 0
        },
        {
            "configuration": "Normal Policy Actions",
            "sse": m_norm["sse"],
            "delta_sse": d_sse_norm,
            "dev_r2": compute_dev_r2(y_true, y_pred_normal),
            "active_count": int(np.sum(policy_actions != 0.0))
        },
        {
            "configuration": "Reversed Policy Actions (-a)",
            "sse": m_rev["sse"],
            "delta_sse": d_sse_rev,
            "dev_r2": compute_dev_r2(y_true, y_pred_reversed),
            "active_count": int(np.sum(reversed_actions != 0.0))
        }
    ]

    df_rev = pd.DataFrame(records)
    csv_path = STAGE55_RESULTS_DIR / "stage55_action_reversal.csv"
    df_rev.to_csv(csv_path, index=False)
    print(f"\nSaved action reversal test results to {csv_path}")

    # Asymmetry ratio
    # Reversed actions should be distinctly worse than normal actions
    if d_sse_rev <= d_sse_norm:
        print("\nCRITICAL FAILURE: Reversed actions performed as well or better than normal actions!")
        print("Investigate potential symmetric bias or data leakage.")
        sys.exit(1)
    else:
        print("\nACTION REVERSAL TEST: PASSED. Inverting actions severely degrades squared error as expected.")


if __name__ == "__main__":
    run_action_reversal_test()
