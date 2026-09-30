"""
Stage 53 - Step 10: Residual Magnitude Consensus
Calculates neighbour residual magnitude stability:
  - M(x) = median_{j in N(x)} |e_j|
  - D(x) = MAD(|e_j|)
  - R(x) = M(x) / (D(x) + 10^-6)
Produces results/stage53/stage53_magnitude_consensus.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR


def run_residual_magnitude_consensus():
    print("=" * 80)
    print("STAGE 53 - STEP 10: RESIDUAL MAGNITUDE CONSENSUS")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    preds_file = STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv"
    df = pd.read_csv(preds_file)
    N = len(df)

    # Load 4 manifold NPZs to inspect absolute magnitude dispersion
    chem_data = np.load(STAGE53_RESULTS_DIR / "stage53_chem_neighbours.npz", allow_pickle=True)
    geom_data = np.load(STAGE53_RESULTS_DIR / "stage53_geom_neighbours.npz", allow_pickle=True)
    mech_data = np.load(STAGE53_RESULTS_DIR / "stage53_mech_neighbours.npz", allow_pickle=True)
    pca_data = np.load(STAGE53_RESULTS_DIR / "stage53_pca_neighbours.npz", allow_pickle=True)

    abs_corrections = np.column_stack([
        np.abs(chem_data["C_median"]),
        np.abs(geom_data["C_median"]),
        np.abs(mech_data["C_median"]),
        np.abs(pca_data["C_median"])
    ])

    M_x = np.median(abs_corrections, axis=1)
    mad_dev = np.abs(abs_corrections - M_x[:, None])
    D_x = np.median(mad_dev, axis=1)
    R_x = M_x / (D_x + 1e-6)

    df_mag = pd.DataFrame({
        "mutation_id": df["mutation_id"],
        "complex_id": df["complex_id"],
        "M_magnitude": M_x,
        "D_dispersion": D_x,
        "R_stability_ratio": R_x,
        "fold": df["fold"]
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_magnitude_consensus.csv"
    df_mag.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv} ({len(df_mag)} rows)")
    print(f"  Median M(x): {np.median(M_x):.4f}")
    print(f"  Median D(x): {np.median(D_x):.4f}")
    print(f"  Median R(x): {np.median(R_x):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_residual_magnitude_consensus()
