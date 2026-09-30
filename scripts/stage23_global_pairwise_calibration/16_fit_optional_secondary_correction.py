"""
Stage 23 - Step 16: Fit Optional Secondary Correction & 2D Surface
==================================================================
Tests:
  1. Smooth 2D surface g(p, y_champ) using Bilinear2DCalibrator
  2. Low-capacity secondary correction on strictly orthogonalized features:
       r_rem = r - g_best(p) ~ beta * X_orth
Evaluates 5-fold cross-validation generalization strictly on training data.
Saves to results/stage23/stage23_secondary_correction.json.
"""

import os
import sys
import json
import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import Bilinear2DCalibrator, PiecewiseLinearCalibrator

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 16: FIT OPTIONAL SECONDARY CORRECTION & 2D SURFACE")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    orth_data = np.load("data/stage23/orthogonal_secondary_features.npz")
    X_orth = orth_data['X_orth_train']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))

    # 2. Fit 2D Bilinear Surface: g(p, y_champ) = a1*p + a2*p*y_champ
    m_2d = Bilinear2DCalibrator(alpha_ridge=5.0)
    m_2d.fit(p, y_champ_oof, r)

    oof_2d = np.zeros_like(r)
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)
        fold_2d = Bilinear2DCalibrator(alpha_ridge=5.0)
        fold_2d.fit(p[tr_m], y_champ_oof[tr_m], r[tr_m])
        oof_2d[val_m] = fold_2d.predict(p[val_m], y_champ_oof[val_m])

    sse_2d_cv = float(np.sum((r - oof_2d) ** 2))
    d_sse_2d = sse_2d_cv - sse_champ
    r2_2d_cv = 1.0 - (sse_2d_cv / sst_train)

    print(f"2D Bilinear Surface g(p, y_champ):")
    print(f"  CV SSE   : {sse_2d_cv:.4f} (ΔSSE = {d_sse_2d:+.4f}, R² = {r2_2d_cv:.6f})")

    # 3. Fit Secondary Orthogonal Feature on residual after best 1D calibration
    best_1d = PiecewiseLinearCalibrator(init_alpha=0.08, init_c=0.5).fit(p, r)
    pred_1d = best_1d.predict(p)
    r_rem = r - pred_1d

    oof_orth_res = np.zeros_like(r)
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)
        fold_ridge = Ridge(alpha=10.0, fit_intercept=False)
        fold_ridge.fit(X_orth[tr_m], r_rem[tr_m])
        oof_orth_res[val_m] = fold_ridge.predict(X_orth[val_m])

    sse_comb_cv = float(np.sum((r - (pred_1d + oof_orth_res)) ** 2))
    d_sse_comb = sse_comb_cv - sse_champ
    r2_comb_cv = 1.0 - (sse_comb_cv / sst_train)

    print(f"\nBest 1D + Orthogonal Secondary Features:")
    print(f"  CV SSE   : {sse_comb_cv:.4f} (ΔSSE = {d_sse_comb:+.4f}, R² = {r2_comb_cv:.6f})")

    summary = {
        "model_2d": {
            "cv_sse": sse_2d_cv,
            "cv_delta_sse": d_sse_2d,
            "cv_capital_r2": r2_2d_cv
        },
        "model_1d_plus_orth": {
            "cv_sse": sse_comb_cv,
            "cv_delta_sse": d_sse_comb,
            "cv_capital_r2": r2_comb_cv
        }
    }

    with open("results/stage23/stage23_secondary_correction.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nSecondary correction and 2D surface evaluation completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
