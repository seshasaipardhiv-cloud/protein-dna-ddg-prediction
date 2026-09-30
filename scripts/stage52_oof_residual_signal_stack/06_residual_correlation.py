"""
Stage 52 - Step 06: Pairwise Residual Correlation Matrix
Computes the full correlation matrix between all candidate expert residual corrections c_j,
as well as their correlation with e_41.
Produces results/stage52/stage52_residual_correlation_matrix.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import STAGE52_RESULTS_DIR


def run_residual_correlation():
    print("=" * 80)
    print("STAGE 52 - STEP 06: PAIRWISE RESIDUAL CORRELATION MATRIX")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    data = np.load(STAGE52_RESULTS_DIR / "stage52_oof_expert_predictions.npz", allow_pickle=True)
    C_oof = data["C_oof"]
    expert_names = list(data["expert_names"])
    e41 = data["e_stage41"]

    # Combine C_oof with e41
    matrix_data = np.column_stack([C_oof, e41])
    col_names = expert_names + ["e_stage41"]

    # Compute correlation matrix
    df_matrix = pd.DataFrame(matrix_data, columns=col_names)
    corr_df = df_matrix.corr()

    out_csv = STAGE52_RESULTS_DIR / "stage52_residual_correlation_matrix.csv"
    corr_df.to_csv(out_csv)

    print(f"  [SAVED] {out_csv} ({corr_df.shape})")
    print("\n  Top correlations with e_stage41:")
    s = corr_df["e_stage41"].drop("e_stage41").sort_values(ascending=False)
    for name, r in s.items():
        print(f"    {name:25s}: r = {r:+.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_residual_correlation()
