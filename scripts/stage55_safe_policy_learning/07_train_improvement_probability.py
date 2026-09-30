"""
Stage 55 - Step 07: Train Improvement Probability Model
Trains a calibrated probabilistic classifier estimating:
  P(U(a) > 0 | x, a) = P(2*a*e_{54} > a^2 | x, a)
under 5-fold PDB-grouped cross-validation.
Produces:
  - results/stage55/stage55_improvement_probability.csv
  - results/stage55/stage55_improvement_probability.npz
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STANDARD_ACTION_GRID
)
from src.models.stage55.utility import ImprovementProbabilityModel


def run_train_improvement_probability():
    print("=" * 80)
    print("STAGE 55 - STEP 07: TRAIN IMPROVEMENT PROBABILITY MODEL")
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
    N = len(e_s54)
    action_grid = STANDARD_ACTION_GRID

    oof_prob_matrix = np.zeros((N, len(action_grid)), dtype=np.float64)
    oof_p_positive = np.zeros(N, dtype=np.float64)

    # 2. 5-fold PDB-grouped CV
    for f in unique_folds:
        val_idx = (folds == f)
        tr_idx = ~val_idx

        prob_model = ImprovementProbabilityModel(C=1.0)
        prob_model.fit(X_tr[tr_idx], e_s54[tr_idx])

        oof_p_positive[val_idx] = prob_model.predict_prob_positive_residual(X_tr[val_idx])
        oof_prob_matrix[val_idx] = prob_model.predict_prob_improvement(X_tr[val_idx], action_grid)

    # 3. Create summary table
    col_names = [f"P_imp_{a:+.4f}" for a in action_grid]
    df_probs = pd.DataFrame(oof_prob_matrix, columns=col_names)
    df_probs.insert(0, "fold", folds)
    df_probs.insert(0, "complex_id", complex_ids)
    df_probs.insert(0, "mutation_id", mutation_ids)
    df_probs.insert(3, "P_e_positive", oof_p_positive)

    csv_path = STAGE55_RESULTS_DIR / "stage55_improvement_probability.csv"
    df_probs.to_csv(csv_path, index=False)
    print(f"Saved improvement probabilities to {csv_path}")

    # 4. Save numpy arrays
    npz_path = STAGE55_RESULTS_DIR / "stage55_improvement_probability.npz"
    np.savez_compressed(
        npz_path,
        oof_prob_matrix=oof_prob_matrix,
        oof_p_positive=oof_p_positive,
        action_grid=action_grid
    )
    print(f"Saved probability archive to {npz_path}")

    print("\nMean Predicted Probability of Improvement by Action:")
    for j, a in enumerate(action_grid):
        print(f"  Action {a:+10.4f}: Mean P(U > 0) = {np.mean(oof_prob_matrix[:, j]):.4f}")


if __name__ == "__main__":
    run_train_improvement_probability()
