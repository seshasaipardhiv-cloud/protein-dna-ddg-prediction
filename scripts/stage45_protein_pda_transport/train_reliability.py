"""
Stage 45 - Step 06: Train Target-Free PDA Reliability
Fits target-free reliability model strictly on training feature vectors:
  - Distance to training manifold in PCA space
  - Density score
  - Prediction magnitude moderation
  - Fold ensemble uncertainty
Computes R_PDA in [0, 1] for OOF and benchmark sets.
Outputs results/stage45/stage45_reliability_scores.npz.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage45.reliability import TargetFreePDAReliability

OUTPUT_DIR = PROJECT_ROOT / "results" / "stage45"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

def run_train_reliability():
    print("=" * 70)
    print("STAGE 45 - STEP 06: TRAIN TARGET-FREE PDA RELIABILITY")
    print("=" * 70)

    # Load OOF features and predictions
    pda_oof_data = np.load(OUTPUT_DIR / "stage45_oof_pda_predictions.npz")
    X_oof = pda_oof_data["X_oof"]
    y_pda_oof = pda_oof_data["y_pda_5fold"]
    ensemble_std_oof = pda_oof_data["ensemble_std_oof"]

    # Load Benchmark features
    df_bm = pd.read_parquet(PROJECT_ROOT / "results" / "stage43" / "STAGE43_FEATURES_BENCH.parquet")
    feature_cols = [c for c in df_bm.columns if c not in ["ddg", "complex_id"]]
    X_bm = df_bm[feature_cols].values

    # Load Benchmark PDA predictions from Stage 44 / Stage 43
    s44_preds = pd.read_csv(PROJECT_ROOT / "results" / "stage44" / "STAGE44_PREDICTIONS.csv")
    y_pda_bm = s44_preds["y_pda_mutpred_standalone"].values

    # Fit reliability strictly on training feature vectors
    rel_model = TargetFreePDAReliability(n_components=5)
    rel_model.fit(X_oof)
    print("Fitted TargetFreePDAReliability on training manifold.")

    # Compute OOF reliability
    r_oof_comp = rel_model.compute_composite_reliability(X_oof, y_pda_oof, ensemble_std=ensemble_std_oof)
    r_oof_dens = rel_model.compute_density_reliability(X_oof)
    r_oof_mag = rel_model.compute_magnitude_reliability(y_pda_oof)

    # Compute Benchmark reliability (strictly target-free)
    r_bm_comp = rel_model.compute_composite_reliability(X_bm, y_pda_bm, ensemble_std=None)
    r_bm_dens = rel_model.compute_density_reliability(X_bm)
    r_bm_mag = rel_model.compute_magnitude_reliability(y_pda_bm)

    print(f"OOF Composite Reliability: mean={np.mean(r_oof_comp):.4f}, std={np.std(r_oof_comp):.4f}, min={np.min(r_oof_comp):.4f}, max={np.max(r_oof_comp):.4f}")
    print(f"BM  Composite Reliability: mean={np.mean(r_bm_comp):.4f}, std={np.std(r_bm_comp):.4f}, min={np.min(r_bm_comp):.4f}, max={np.max(r_bm_comp):.4f}")

    out_file = OUTPUT_DIR / "stage45_reliability_scores.npz"
    np.savez_compressed(
        out_file,
        r_oof_comp=r_oof_comp,
        r_oof_dens=r_oof_dens,
        r_oof_mag=r_oof_mag,
        r_bm_comp=r_bm_comp,
        r_bm_dens=r_bm_dens,
        r_bm_mag=r_bm_mag,
    )
    print(f"Saved reliability scores to {out_file}")

    return out_file

if __name__ == "__main__":
    run_train_reliability()
