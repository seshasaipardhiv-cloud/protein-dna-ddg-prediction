"""
Stage 55 - Step 03: Build Counterfactual Utility Table
For every development mutation and candidate action a in the discrete action grid:
  U_i(a) = 2 * a * e_{54,i} - a^2
Produces:
  - results/stage55/stage55_counterfactual_utility.csv
  - results/stage55/stage55_counterfactual_utility.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID, COMPACT_ACTION_GRID
)
from src.models.stage55.utility import (
    compute_counterfactual_utility, build_counterfactual_utility_table
)


def run_build_counterfactual_utility():
    print("=" * 80)
    print("STAGE 55 - STEP 03: BUILD COUNTERFACTUAL UTILITY TABLE")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    print(f"Loaded {len(e_s54)} development mutations.")

    # 2. Build utility tables for standard and compact grids
    U_std = build_counterfactual_utility_table(e_s54, STANDARD_ACTION_GRID)
    U_comp = build_counterfactual_utility_table(e_s54, COMPACT_ACTION_GRID)

    # Check: action 0 has strictly 0 utility
    zero_idx = np.where(STANDARD_ACTION_GRID == 0.0)[0][0]
    assert np.all(U_std[:, zero_idx] == 0.0), "Action 0 must have exactly zero utility!"

    # 3. Create tabular summary
    col_names = [f"U_act_{a:+.4f}" for a in STANDARD_ACTION_GRID]
    df_util = pd.DataFrame(U_std, columns=col_names)
    df_util.insert(0, "fold", folds)
    df_util.insert(0, "complex_id", complex_ids)
    df_util.insert(0, "mutation_id", mutation_ids)
    df_util.insert(3, "e_stage54", e_s54)

    csv_path = STAGE55_RESULTS_DIR / "stage55_counterfactual_utility.csv"
    df_util.to_csv(csv_path, index=False)
    print(f"Saved counterfactual utility table to {csv_path}")

    # 4. Save numpy matrices
    npz_path = STAGE55_RESULTS_DIR / "stage55_counterfactual_utility.npz"
    np.savez_compressed(
        npz_path,
        U_std=U_std,
        U_comp=U_comp,
        standard_grid=STANDARD_ACTION_GRID,
        compact_grid=COMPACT_ACTION_GRID
    )
    print(f"Saved utility matrices to {npz_path}")

    # 5. Print summary statistics
    print("\nCounterfactual Utility Summary (Standard Grid):")
    print("-" * 65)
    print(f"{'Action':>10} | {'Mean Utility':>14} | {'Median Utility':>14} | {'Pos Frac':>10}")
    print("-" * 65)
    for j, a in enumerate(STANDARD_ACTION_GRID):
        u_col = U_std[:, j]
        pos_frac = np.mean(u_col > 0)
        print(f"{a:+10.4f} | {np.mean(u_col):+14.6f} | {np.median(u_col):+14.6f} | {pos_frac*100:9.1f}%")
    print("-" * 65)


if __name__ == "__main__":
    run_build_counterfactual_utility()
