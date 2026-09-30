"""
Stage 53 - Step 08: Assemble Cross-Complex Residual Predictions
Aggregates predictions from all four independent cross-complex manifolds (Chem, Geom, Mech, PCA):
  - Mean & Median corrections
  - Directional sign agreements (A_k)
  - Nearest neighbour distances (d_k_min)
Produces results/stage53/stage53_neighbour_predictions.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR


def run_build_cross_complex_residuals():
    print("=" * 80)
    print("STAGE 53 - STEP 08: ASSEMBLE CROSS-COMPLEX RESIDUAL PREDICTIONS")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load dev metadata
    dev_data = np.load(STAGE53_RESULTS_DIR / "stage53_development_data.npz", allow_pickle=True)
    mutation_ids = dev_data["mutation_ids"]
    complex_ids = dev_data["complex_ids"]
    y_true = dev_data["y_true"]
    y_stage47 = dev_data["y_stage47"]
    e_stage47 = dev_data["e_stage47"]
    folds = dev_data["folds"]

    # 2. Load 4 manifold NPZs
    chem_data = np.load(STAGE53_RESULTS_DIR / "stage53_chem_neighbours.npz", allow_pickle=True)
    geom_data = np.load(STAGE53_RESULTS_DIR / "stage53_geom_neighbours.npz", allow_pickle=True)
    mech_data = np.load(STAGE53_RESULTS_DIR / "stage53_mech_neighbours.npz", allow_pickle=True)
    pca_data = np.load(STAGE53_RESULTS_DIR / "stage53_pca_neighbours.npz", allow_pickle=True)

    # 3. Assemble dataframe
    df_preds = pd.DataFrame({
        "mutation_id": mutation_ids,
        "complex_id": complex_ids,
        "y_true": y_true,
        "y_stage47": y_stage47,
        "e_stage47": e_stage47,
        "fold": folds,

        # Chemistry Manifold
        "C_chem_mean": chem_data["C_mean"],
        "C_chem_med": chem_data["C_median"],
        "A_chem": chem_data["sign_agreement"],
        "d_chem_min": chem_data["min_distance"],

        # Geometry Manifold
        "C_geom_mean": geom_data["C_mean"],
        "C_geom_med": geom_data["C_median"],
        "A_geom": geom_data["sign_agreement"],
        "d_geom_min": geom_data["min_distance"],

        # Mechanism Manifold
        "C_mech_mean": mech_data["C_mean"],
        "C_mech_med": mech_data["C_median"],
        "A_mech": mech_data["sign_agreement"],
        "d_mech_min": mech_data["min_distance"],

        # PCA Manifold
        "C_pca_mean": pca_data["C_mean"],
        "C_pca_med": pca_data["C_median"],
        "A_pca": pca_data["sign_agreement"],
        "d_pca_min": pca_data["min_distance"],
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv"
    df_preds.to_csv(out_csv, index=False)

    print(f"  [SAVED] {out_csv} ({len(df_preds)} rows)")
    print("=" * 80)


if __name__ == "__main__":
    run_build_cross_complex_residuals()
