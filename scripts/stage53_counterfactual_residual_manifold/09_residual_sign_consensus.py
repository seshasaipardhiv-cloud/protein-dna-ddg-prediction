"""
Stage 53 - Step 09: Residual Sign Consensus & Cross-Manifold Agreement
Computes directional sign agreement across the 4 independent manifolds:
  - C_consensus = median(C_chem, C_geom, C_mech, C_pca)
  - D_C = MAD(C_chem, C_geom, C_mech, C_pca)
  - N_agree = number of manifolds agreeing on the sign of C_consensus
  - Mean directional agreement A_bar(x)
Produces results/stage53/stage53_residual_consensus.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR


def run_residual_sign_consensus():
    print("=" * 80)
    print("STAGE 53 - STEP 09: RESIDUAL SIGN CONSENSUS & CROSS-MANIFOLD AGREEMENT")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv"
    if not preds_file.exists():
        raise RuntimeError(f"Missing {preds_file}. Run Step 08 first.")

    df = pd.read_csv(preds_file)
    N = len(df)

    # 4 manifold corrections (using robust median neighbour estimates)
    C_mat = np.column_stack([
        df["C_chem_med"].values,
        df["C_geom_med"].values,
        df["C_mech_med"].values,
        df["C_pca_med"].values
    ])

    A_mat = np.column_stack([
        df["A_chem"].values,
        df["A_geom"].values,
        df["A_mech"].values,
        df["A_pca"].values
    ])

    # Cross-manifold consensus correction: C_consensus = median(C_1, C_2, C_3, C_4)
    C_consensus = np.median(C_mat, axis=1)

    # Cross-manifold dispersion: MAD across manifolds
    abs_dev = np.abs(C_mat - C_consensus[:, None])
    D_C = np.median(abs_dev, axis=1)

    # Direction of consensus
    sign_consensus = np.sign(C_consensus)

    # Count of manifolds agreeing with consensus sign
    signs_mat = np.sign(C_mat)
    # Check agreement (treating sign==0 as matching if consensus==0)
    agree_mat = (signs_mat == sign_consensus[:, None])
    N_agree = np.sum(agree_mat, axis=1)

    # Mean directional confidence
    A_mean = np.mean(A_mat, axis=1)

    df_consensus = pd.DataFrame({
        "mutation_id": df["mutation_id"],
        "complex_id": df["complex_id"],
        "y_true": df["y_true"],
        "y_stage47": df["y_stage47"],
        "e_stage47": df["e_stage47"],
        "C_consensus": C_consensus,
        "D_C": D_C,
        "sign_consensus": sign_consensus,
        "N_agree": N_agree,
        "A_mean": A_mean,
        "fold": df["fold"]
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_residual_consensus.csv"
    df_consensus.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv} ({len(df_consensus)} rows)")
    print(f"  N_agree distribution:")
    vc = df_consensus["N_agree"].value_counts().sort_index(ascending=False)
    for n_agr, cnt in vc.items():
        pct = cnt / N * 100.0
        print(f"    {n_agr}/4 manifolds agreeing: {cnt:4d} mutations ({pct:5.1f}%)")
    print(f"  Mean A_mean: {np.mean(A_mean):.4f}")
    print(f"  Mean |C_consensus|: {np.mean(np.abs(C_consensus)):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_residual_sign_consensus()
