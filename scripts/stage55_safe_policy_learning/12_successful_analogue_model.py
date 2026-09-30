"""
Stage 55 - Step 12: Cross-Complex Analogue Success Model
For every validation mutation and candidate action a in A:
  - Finds nearest historical mutations strictly from other PDB complexes
  - Evaluates the historical empirical fraction where U(a) = 2*a*e - a^2 > 0
Produces:
  - results/stage55/stage55_analogue_success.csv
  - results/stage55/stage55_analogue_success.npz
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
from src.models.stage55.policy import CrossComplexAnalogueModel


def run_successful_analogue_model():
    print("=" * 80)
    print("STAGE 55 - STEP 12: CROSS-COMPLEX ANALOGUE SUCCESS MODEL")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data
    dev_data = np.load(STAGE55_RESULTS_DIR / "stage55_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    e_s54 = dev_data["e_stage54"]
    folds = dev_data["folds"]

    feat_data = np.load(STAGE55_RESULTS_DIR / "stage55_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]

    unique_folds = np.unique(folds)
    N = len(mutation_ids)
    action_grid = STANDARD_ACTION_GRID

    oof_analogue_matrix = np.zeros((N, len(action_grid)), dtype=np.float64)

    # 2. 5-fold PDB-grouped CV
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        analogue_model = CrossComplexAnalogueModel(k_neighbours=15)
        analogue_model.fit(X_tr[tr_idx], complex_ids[tr_idx], e_s54[tr_idx])

        for j, a in enumerate(action_grid):
            oof_analogue_matrix[val_idx, j] = analogue_model.evaluate_analogue_success(
                X_tr[val_idx], complex_ids[val_idx], a
            )

    # 3. Create tabular summary
    col_names = [f"analogue_P_{a:+.4f}" for a in action_grid]
    df_analogue = pd.DataFrame(oof_analogue_matrix, columns=col_names)
    df_analogue.insert(0, "fold", folds)
    df_analogue.insert(0, "complex_id", complex_ids)
    df_analogue.insert(0, "mutation_id", mutation_ids)

    csv_path = STAGE55_RESULTS_DIR / "stage55_analogue_success.csv"
    df_analogue.to_csv(csv_path, index=False)
    print(f"Saved analogue success rates to {csv_path}")

    # 4. Save numpy archive
    npz_path = STAGE55_RESULTS_DIR / "stage55_analogue_success.npz"
    np.savez_compressed(
        npz_path,
        oof_analogue_matrix=oof_analogue_matrix,
        action_grid=action_grid
    )
    print(f"Saved analogue archive to {npz_path}")

    print("\nMean Cross-Complex Analogue Success Rate by Action:")
    for j, a in enumerate(action_grid):
        print(f"  Action {a:+10.4f}: Mean P_analogue(U > 0) = {np.mean(oof_analogue_matrix[:, j]):.4f}")


if __name__ == "__main__":
    run_successful_analogue_model()
