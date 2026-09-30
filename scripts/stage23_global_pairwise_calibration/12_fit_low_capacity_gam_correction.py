"""
Stage 23 - Step 12: Fit Low-Capacity GAM Correction
===================================================
Fits a smooth, low-capacity natural spline GAM:
  g(p) with g(0) = 0 and Ridge regularization
Evaluates in-sample OOF and 5-fold cross-validation performance.
Saves to models/stage23/gam_model.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import LowCapacityGAMCalibrator

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 12: FIT LOW-CAPACITY GAM CORRECTION")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))

    # 2. Fit GAM calibrator
    gam_calib = LowCapacityGAMCalibrator(alpha_ridge=5.0)
    gam_calib.fit(p, r)

    # Verify zero anchor
    g_0 = float(gam_calib.predict(np.array([0.0]))[0])
    assert abs(g_0) < 1e-6, f"Zero-anchor violation in GAM: g(0) = {g_0}"

    # In-sample OOF
    in_sample_pred = gam_calib.predict(p)
    sse_in = float(np.sum((r - in_sample_pred) ** 2))
    d_sse_in = sse_in - sse_champ

    # 3. 5-Fold Cross-Validation evaluation
    oof_preds = np.zeros_like(r)
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)
        fold_gam = LowCapacityGAMCalibrator(alpha_ridge=5.0)
        fold_gam.fit(p[tr_m], r[tr_m])
        oof_preds[val_m] = fold_gam.predict(p[val_m])

    sse_cv = float(np.sum((r - oof_preds) ** 2))
    d_sse_cv = sse_cv - sse_champ
    r2_cv = 1.0 - (sse_cv / sst_train)

    print(f"Low-Capacity GAM Fit:")
    print(f"  Ridge Regularization : alpha = {gam_calib.alpha_ridge}")
    print(f"  Coefficients         : {[round(float(c), 5) for c in gam_calib.model_.coef_]}")
    print(f"  Zero-Anchor g(0)     : {g_0:.6f} [PASSED]")
    print(f"  In-sample OOF SSE    : {sse_in:.4f} (ΔSSE = {d_sse_in:+.4f})")
    print(f"  5-Fold CV SSE        : {sse_cv:.4f} (ΔSSE = {d_sse_cv:+.4f}, R² = {r2_cv:.6f})")

    summary = {
        "model_type": "LowCapacityGAMCalibrator",
        "alpha_ridge": gam_calib.alpha_ridge,
        "coefs": [float(c) for c in gam_calib.model_.coef_],
        "g_zero": g_0,
        "sse_in_sample": sse_in,
        "delta_sse_in_sample": d_sse_in,
        "sse_cv": sse_cv,
        "delta_sse_cv": d_sse_cv,
        "capital_r2_cv": r2_cv
    }

    with open("models/stage23/gam_model.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    with open("results/stage23/stage23_gam.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nLow-capacity GAM correction evaluated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
