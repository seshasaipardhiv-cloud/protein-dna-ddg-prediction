"""
Stage 23 - Step 13: Fit Piecewise Linear Correction
===================================================
Fits constrained continuous piecewise linear model with saturation bounds:
  g(p) = clip(alpha * p, -c_neg, c_pos)
Satisfies g(0) = 0 and sign(g(p)) = sign(p).
Evaluates in-sample OOF and 5-fold cross-validation performance.
Saves to models/stage23/piecewise_linear_model.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import PiecewiseLinearCalibrator

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 13: FIT PIECEWISE LINEAR CORRECTION")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))

    # 2. Fit piecewise linear calibrator
    pw_calib = PiecewiseLinearCalibrator(init_alpha=0.08, init_c=0.5)
    pw_calib.fit(p, r)

    # Verify zero-anchor
    g_0 = float(pw_calib.predict(np.array([0.0]))[0])
    assert abs(g_0) < 1e-6, f"Zero-anchor violation: g(0) = {g_0}"

    # In-sample OOF
    in_sample_pred = pw_calib.predict(p)
    sse_in = float(np.sum((r - in_sample_pred) ** 2))
    d_sse_in = sse_in - sse_champ

    # 3. 5-Fold Cross-Validation evaluation
    oof_preds = np.zeros_like(r)
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)
        fold_pw = PiecewiseLinearCalibrator(init_alpha=0.08, init_c=0.5)
        fold_pw.fit(p[tr_m], r[tr_m])
        oof_preds[val_m] = fold_pw.predict(p[val_m])

    sse_cv = float(np.sum((r - oof_preds) ** 2))
    d_sse_cv = sse_cv - sse_champ
    r2_cv = 1.0 - (sse_cv / sst_train)

    print(f"Piecewise Linear Fit:")
    print(f"  Optimal alpha      : {pw_calib.alpha_:.5f}")
    print(f"  Saturation Bounds  : [-{pw_calib.c_neg_:.4f}, +{pw_calib.c_pos_:.4f}]")
    print(f"  Zero-Anchor g(0)   : {g_0:.6f} [PASSED]")
    print(f"  In-sample OOF SSE  : {sse_in:.4f} (ΔSSE = {d_sse_in:+.4f})")
    print(f"  5-Fold CV SSE      : {sse_cv:.4f} (ΔSSE = {d_sse_cv:+.4f}, R² = {r2_cv:.6f})")

    summary = {
        "model_type": "PiecewiseLinearCalibrator",
        "alpha": pw_calib.alpha_,
        "c_neg": pw_calib.c_neg_,
        "c_pos": pw_calib.c_pos_,
        "g_zero": g_0,
        "sse_in_sample": sse_in,
        "delta_sse_in_sample": d_sse_in,
        "sse_cv": sse_cv,
        "delta_sse_cv": d_sse_cv,
        "capital_r2_cv": r2_cv
    }

    with open("models/stage23/piecewise_linear_model.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    with open("results/stage23/stage23_piecewise_linear.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nPiecewise linear correction evaluated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
