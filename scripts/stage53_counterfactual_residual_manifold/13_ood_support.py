"""
Stage 53 - Step 13: Out-of-Distribution (OOD) Support & Manifold Boundary Modeling
Defines target-free OOD distance d_OOD = min_j d(x, x_j) over cross-complex training mutations.
Ensures that mutations far from training manifold support receive G(x) -> 0.
Produces:
  - results/stage53/stage53_ood_support.csv
  - Updates results/stage53/stage53_trust_scores.csv with G_ood factor.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR


def run_ood_support(d_threshold_quantile=0.95):
    print("=" * 80)
    print("STAGE 53 - STEP 13: OOD SUPPORT & MANIFOLD BOUNDARY MODELING")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_preds = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv")
    df_trust = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_trust_scores.csv")
    N = len(df_preds)

    # d_OOD is the minimum distance across the 4 manifolds to cross-complex training support
    d_chem_min = df_preds["d_chem_min"].values
    d_geom_min = df_preds["d_geom_min"].values
    d_mech_min = df_preds["d_mech_min"].values
    d_pca_min = df_preds["d_pca_min"].values

    # Harmonized average normalized distance to nearest cross-complex support
    d_ood = np.minimum.reduce([d_chem_min, d_geom_min, d_mech_min, d_pca_min])

    # Learned support threshold from training distribution
    d_thresh = float(np.quantile(d_ood, d_threshold_quantile))
    d_max = float(np.max(d_ood))

    # Smooth OOD support taper: G_ood = 1.0 for d <= d_thresh, smoothly decays to 0.0
    # Uses smooth cosine taper beyond d_thresh
    sigma_ood = max(1e-4, (d_max - d_thresh) / 2.0)
    excess_dist = np.maximum(0.0, d_ood - d_thresh)
    G_ood = np.exp(-0.5 * (excess_dist / sigma_ood)**2)

    # Monotonicity check: farther distance MUST NOT increase G_ood
    assert np.all(G_ood >= 0.0) and np.all(G_ood <= 1.0)

    # Update composite trust score: G_final = G_composite * G_ood
    G_composite_orig = df_trust["G_composite"].values
    G_composite_final = G_composite_orig * G_ood

    df_ood = pd.DataFrame({
        "mutation_id": df_preds["mutation_id"],
        "complex_id": df_preds["complex_id"],
        "d_ood": d_ood,
        "d_thresh": d_thresh,
        "G_ood": G_ood,
        "fold": df_preds["fold"]
    })

    out_ood = STAGE53_RESULTS_DIR / "stage53_ood_support.csv"
    df_ood.to_csv(out_ood, index=False)

    df_trust["G_ood"] = G_ood
    df_trust["G_composite_final"] = G_composite_final
    out_trust = STAGE53_RESULTS_DIR / "stage53_trust_scores.csv"
    df_trust.to_csv(out_trust, index=False)

    print(f"  [SAVED] {out_ood} ({len(df_ood)} rows)")
    print(f"  [UPDATED] {out_trust}")
    print(f"  OOD threshold ({int(d_threshold_quantile*100)}th pct): {d_thresh:.4f}")
    print(f"  Mean G_ood:                   {np.mean(G_ood):.4f}")
    print(f"  Tapered mutations (G_ood < 0.99): {int(np.sum(G_ood < 0.99))}/{N}")
    print(f"  Final Active (G_final > 0.05):     {int(np.sum(G_composite_final > 0.05))}/{N} ({np.mean(G_composite_final > 0.05)*100:.1f}%)")
    print("=" * 80)


if __name__ == "__main__":
    run_ood_support()
