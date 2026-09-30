"""
Stage 53 - Step 12: Target-Free Trust Gate Construction
Constructs composite trust gate:
    G(x) = G_sign * G_manifold * G_fold * G_distance
where:
  - G_sign = A(x)^p
  - G_manifold = 1.0 if N_agree >= 3 else 0.0
  - G_fold = 1.0 if sign is invariant across folds else 0.0
  - G_distance = exp(-d_min / tau)
Produces results/stage53/stage53_trust_scores.csv.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage53 import STAGE53_RESULTS_DIR


def run_trust_gate(tau=5.0, p=2.0):
    print("=" * 80)
    print("STAGE 53 - STEP 12: TARGET-FREE TRUST GATE CONSTRUCTION")
    print("=" * 80)

    STAGE53_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    df_cons = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_residual_consensus.csv")
    df_fold = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_fold_stability.csv")
    df_preds = pd.read_csv(STAGE53_RESULTS_DIR / "stage53_neighbour_predictions.csv")

    N = len(df_cons)

    # 1. G_sign: A_mean ^ p
    A_mean = df_cons["A_mean"].values
    G_sign = np.clip(A_mean, 0.0, 1.0) ** p

    # 2. G_manifold: 1.0 if N_agree >= 3, else 0.0
    N_agree = df_cons["N_agree"].values
    G_manifold = np.where(N_agree >= 3, 1.0, 0.0)

    # 3. G_fold: sign invariance across folds
    G_fold = df_fold["G_fold"].values

    # 4. G_distance: exp(-d_min / tau)
    min_dists = np.minimum.reduce([
        df_preds["d_chem_min"].values,
        df_preds["d_geom_min"].values,
        df_preds["d_mech_min"].values,
        df_preds["d_pca_min"].values
    ])
    G_distance = np.exp(-min_dists / tau)

    # Composite trust score
    G_composite = G_sign * G_manifold * G_fold * G_distance
    assert np.all((G_composite >= 0.0) & (G_composite <= 1.0))

    df_trust = pd.DataFrame({
        "mutation_id": df_cons["mutation_id"],
        "complex_id": df_cons["complex_id"],
        "G_sign": G_sign,
        "G_manifold": G_manifold,
        "G_fold": G_fold,
        "min_dist": min_dists,
        "G_distance": G_distance,
        "G_composite": G_composite,
        "fold": df_cons["fold"]
    })

    out_csv = STAGE53_RESULTS_DIR / "stage53_trust_scores.csv"
    df_trust.to_csv(out_csv, index=False)

    pct_active = np.mean(G_composite > 0.05) * 100.0
    print(f"  [SAVED] {out_csv} ({len(df_trust)} rows)")
    print(f"  Active mutations (G > 0.05): {int(np.sum(G_composite > 0.05))}/{N} ({pct_active:.1f}%)")
    print(f"  Mean G_composite:            {np.mean(G_composite):.4f}")
    print(f"  Median G_composite:          {np.median(G_composite):.4f}")
    print("=" * 80)


if __name__ == "__main__":
    run_trust_gate()
