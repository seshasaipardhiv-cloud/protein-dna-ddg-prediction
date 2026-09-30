"""
Stage 23 - Step 17: Generate Grouped OOF Predictions
====================================================
Generates out-of-fold predictions for all primary models on the 850 training mutations
under strict 5-fold PDB GroupKFold cross-validation:
  - Base Champion OOF
  - Historical alpha=0.05
  - OOF-Optimal Linear alpha*
  - Foldwise-Shrunk Linear alpha
  - Monotonic Spline
  - Isotonic Regression
  - Piecewise Linear (Saturated)
  - Low-Capacity GAM
  - Smooth 2D Bilinear Surface
  - Best 1D + Orthogonal Secondary Feature
Saves to data/stage23/grouped_oof_predictions.npz.
"""

import os
import sys
import json
import numpy as np
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.calibration_engine import (
    LinearGainCalibrator,
    MonotonicSplineCalibrator,
    IsotonicCalibrator,
    PiecewiseLinearCalibrator,
    LowCapacityGAMCalibrator,
    Bilinear2DCalibrator
)

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 17: GENERATE GROUPED OOF PREDICTIONS")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']
    N = len(y_train)

    orth_data = np.load("data/stage23/orthogonal_secondary_features.npz")
    X_orth = orth_data['X_orth_train']

    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_opt = json.load(fp)
    alpha_star = lin_opt['alpha_star']

    with open("results/stage23/stage23_foldwise_alpha.json", "r") as fp:
        fold_opt = json.load(fp)
    alpha_shrunk = fold_opt['alpha_shrunk']

    # Initialize prediction arrays
    preds = {
        'base_champ': y_champ_oof.copy(),
        'linear_005': (y_champ_oof + 0.05 * p).astype(np.float32),
        'linear_alpha_star': (y_champ_oof + alpha_star * p).astype(np.float32),
        'linear_shrunk': (y_champ_oof + alpha_shrunk * p).astype(np.float32),
        'monotonic_spline': np.zeros(N, dtype=np.float32),
        'isotonic': np.zeros(N, dtype=np.float32),
        'piecewise_linear': np.zeros(N, dtype=np.float32),
        'gam': np.zeros(N, dtype=np.float32),
        'bilinear_2d': np.zeros(N, dtype=np.float32),
        'piecewise_plus_orth': np.zeros(N, dtype=np.float32)
    }

    # 5-Fold GroupKFold Cross-Validation
    for f in range(5):
        tr_m = (folds != f)
        val_m = (folds == f)

        # Spline
        m_spl = MonotonicSplineCalibrator(n_knots=7).fit(p[tr_m], r[tr_m])
        preds['monotonic_spline'][val_m] = y_champ_oof[val_m] + m_spl.predict(p[val_m])

        # Isotonic
        m_iso = IsotonicCalibrator().fit(p[tr_m], r[tr_m])
        preds['isotonic'][val_m] = y_champ_oof[val_m] + m_iso.predict(p[val_m])

        # Piecewise Linear
        m_pw = PiecewiseLinearCalibrator(init_alpha=0.08, init_c=0.5).fit(p[tr_m], r[tr_m])
        pw_pred_val = m_pw.predict(p[val_m])
        preds['piecewise_linear'][val_m] = y_champ_oof[val_m] + pw_pred_val

        # GAM
        m_gam = LowCapacityGAMCalibrator(alpha_ridge=5.0).fit(p[tr_m], r[tr_m])
        preds['gam'][val_m] = y_champ_oof[val_m] + m_gam.predict(p[val_m])

        # 2D Bilinear
        m_2d = Bilinear2DCalibrator(alpha_ridge=5.0).fit(p[tr_m], y_champ_oof[tr_m], r[tr_m])
        preds['bilinear_2d'][val_m] = y_champ_oof[val_m] + m_2d.predict(p[val_m], y_champ_oof[val_m])

        # Piecewise + Orthogonal
        pw_pred_tr = m_pw.predict(p[tr_m])
        r_rem_tr = r[tr_m] - pw_pred_tr
        m_ridge = Ridge(alpha=10.0, fit_intercept=False).fit(X_orth[tr_m], r_rem_tr)
        orth_corr_val = m_ridge.predict(X_orth[val_m])
        preds['piecewise_plus_orth'][val_m] = y_champ_oof[val_m] + pw_pred_val + orth_corr_val

    # Save all OOF predictions
    np.savez_compressed(
        "data/stage23/grouped_oof_predictions.npz",
        y_train=y_train,
        folds=folds,
        **preds
    )

    print("Grouped 5-fold OOF predictions generated successfully for all 10 configurations.")
    print("=" * 80)

if __name__ == "__main__":
    main()
