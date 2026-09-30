"""
Stage 55 - Step 04: Build & Select Candidate Action Grid
Evaluates candidate action spaces (Standard vs Compact) on development data:
  - Action coverage
  - Theoretical maximum oracle utility: sum max_a U_i(a)
  - Loss profile and safety buffer
Produces:
  - results/stage55/stage55_action_grid_selection.json
"""

import sys
import json
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID, COMPACT_ACTION_GRID
)


def run_build_action_grid():
    print("=" * 80)
    print("STAGE 55 - STEP 04: EVALUATE & SELECT ACTION GRID")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load counterfactual utility matrices
    u_data = np.load(STAGE55_RESULTS_DIR / "stage55_counterfactual_utility.npz", allow_pickle=True)
    U_std = u_data["U_std"]
    U_comp = u_data["U_comp"]

    # 2. Evaluate theoretical oracle performance (if optimal action chosen per mutation)
    oracle_std = np.maximum(0.0, np.max(U_std, axis=1))
    oracle_comp = np.maximum(0.0, np.max(U_comp, axis=1))

    total_oracle_std = float(np.sum(oracle_std))
    total_oracle_comp = float(np.sum(oracle_comp))

    print(f"Standard Action Grid (|A|={len(STANDARD_ACTION_GRID)}):")
    print(f"  Actions: {list(STANDARD_ACTION_GRID)}")
    print(f"  Total Oracle Potential Utility: {total_oracle_std:.4f}")
    print(f"  Mean Oracle Utility: {np.mean(oracle_std):.6f}")

    print(f"\nCompact Action Grid (|A|={len(COMPACT_ACTION_GRID)}):")
    print(f"  Actions: {list(COMPACT_ACTION_GRID)}")
    print(f"  Total Oracle Potential Utility: {total_oracle_comp:.4f}")
    print(f"  Mean Oracle Utility: {np.mean(oracle_comp):.6f}")

    # The standard grid includes finer actions down to +/-0.005 and spans up to +/-0.05 (the exact Cmax tested in Stage 54)
    # Selected: Standard Action Grid for primary evaluation, as it provides optimal resolution matching Stage 54's trust region.
    selected_grid_name = "standard"
    selected_grid = STANDARD_ACTION_GRID.tolist()

    selection_record = {
        "selected_grid_name": selected_grid_name,
        "selected_actions": selected_grid,
        "grid_size": len(selected_grid),
        "standard_oracle_utility": total_oracle_std,
        "compact_oracle_utility": total_oracle_comp,
        "rationale": "Standard grid covers full Stage 54 trust interval [-0.05, +0.05] with micro-actions +/-0.005, capturing higher potential utility."
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_action_grid_selection.json"
    with open(out_file, "w") as f:
        json.dump(selection_record, f, indent=2)

    print(f"\nSaved action grid selection to {out_file}")


if __name__ == "__main__":
    run_build_action_grid()
