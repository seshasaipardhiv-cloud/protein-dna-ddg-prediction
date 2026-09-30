"""
Stage 23 - Step 10: Fit Monotonic Spline Correction
===================================================
Fits zero-anchored monotonic cubic spline:
  g(p) with g(0) = 0 and g'(p) >= 0
Evaluates in-sample OOF and 5-fold cross-validation performance.
Saves to models/stage23/monotonic_spline_model.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import MonotonicSplineCalibrator

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 10: FIT MONOTONIC SPLINE CORRECTION")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))

    # 2. Fit full monotonic spline
    spline_calib = MonotonicSplineCalibrator(n_knots=7)
    spline_calib.fit(p, r)

    # Verify invariants
    g_0 = float(spline_calib.predict(np.array([0.0]))[0])
    assert abs(g_0) < 1e-4, f"Zero-anchor violation: g(0) = {g_0}"

    grid = np.linspace(-2.5, 3.0, 100)
    pred_grid = spline_calib.predict(grid)
    diffs = np.diff(pred_grid)
    assert np.all(diffs >= -1e-5), f"Monotonicity violation in spline: min diff = {np.min(diffs)}"

    # 3. 5-Fold Cross-Validation evaluation
    oof_preds = np.zeros_like(r)
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)
        fold_spline = MonotonicSplineCalibrator(n_knots=7)
        fold_spline.fit(p[tr_m], r[tr_m])
        oof_preds[val_m] = fold_spline.predict(p[val_m])

    sse_cv = float(np.sum((r - oof_preds) ** 2))
    d_sse_cv = sse_cv - sse_champ
    r2_cv = 1.0 - (sse_cv / sst_train)

    # In-sample on OOF
    in_sample_pred = spline_calib.predict(p)
    sse_in = float(np.sum((r - in_sample_pred) ** 2))
    d_sse_in = sse_in - sse_champ

    print(f"Monotonic Spline Fit:")
    print(f"  Knots              : {[round(float(k), 4) for k in spline_calib.knots_]}")
    print(f"  Spline Values      : {[round(float(v), 4) for v in spline_calib.vals_]}")
    print(f"  Zero-Anchor g(0)   : {g_0:.6f} [PASSED]")
    print(f"  Monotonicity Check : Non-decreasing [PASSED]")
    print(f"  In-sample OOF SSE  : {sse_in:.4f} (ΔSSE = {d_sse_in:+.4f})")
    print(f"  5-Fold CV SSE      : {sse_cv:.4f} (ΔSSE = {d_sse_cv:+.4f}, R² = {r2_cv:.6f})")

    summary = {
        "model_type": "MonotonicSplineCalibrator",
        "n_knots": len(spline_calib.knots_),
        "knots": [float(x) for x in spline_calib.knots_],
        "vals": [float(x) for x in spline_calib.vals_],
        "g_zero": g_0,
        "sse_in_sample": sse_in,
        "delta_sse_in_sample": d_sse_in,
        "sse_cv": sse_cv,
        "delta_sse_cv": d_sse_cv,
        "capital_r2_cv": r2_cv
    }

    with open("models/stage23/monotonic_spline_model.json", "w") as fp:
        json.dump(summary, fp, indent=2)
    with open("results/stage23/stage23_monotonic_spline.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nMonotonic spline correction fitted successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
