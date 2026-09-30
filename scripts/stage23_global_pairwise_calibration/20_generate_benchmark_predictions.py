"""
Stage 23 - Step 20: Generate Benchmark Predictions
==================================================
Evaluates all 14 candidate models (Models A through N) on the frozen 976-mutation
zero-shot benchmark:
  A: Stage 14/15 Champion Baseline
  B: Stage 21 alpha=0.05
  C: Stage 21 alpha=0.15 Historical Diagnostic
  D: OOF-Optimal Linear alpha*
  E: Foldwise-Shrunk Linear alpha
  F: Monotonic Cubic Spline
  G: Isotonic Regression
  H: Piecewise Linear (Saturated)
  I: Low-Capacity GAM
  J: 2D Bilinear Surface
  K: Best Nonlinear + Orthogonal Secondary Feature
  L: Random Correction Control
  M: Shuffled Correction Control
  N: Permuted Pairwise Signal Control
Saves to data/stage23/benchmark_predictions.npz.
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
from src.models.stage23.negative_controls import (
    generate_random_correction,
    generate_shuffled_correction,
    generate_permuted_pairwise
)

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 20: GENERATE BENCHMARK PREDICTIONS")
    print("=" * 80)

    # 1. Load training data to fit final models
    train_data = np.load("data/stage23/pairwise_residual_dataset.npz")
    r_tr = train_data['residuals']
    p_tr = train_data['p_train']
    y_champ_oof = train_data['y_champ_oof']

    # 2. Load benchmark data
    pw_data = np.load("data/stage23/pairwise_oof_corrections.npz")
    p_bench = pw_data['p_bench']
    y_champ_b = pw_data['y_champ_bench']

    orth_data = np.load("data/stage23/orthogonal_secondary_features.npz")
    X_orth_tr = orth_data['X_orth_train']
    X_orth_b = orth_data['X_orth_bench']

    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        lin_opt = json.load(fp)
    alpha_star = lin_opt['alpha_star']

    with open("results/stage23/stage23_foldwise_alpha.json", "r") as fp:
        fold_opt = json.load(fp)
    alpha_shrunk = fold_opt['alpha_shrunk']

    # 3. Fit models on training data
    m_spline = MonotonicSplineCalibrator(n_knots=7).fit(p_tr, r_tr)
    m_iso = IsotonicCalibrator().fit(p_tr, r_tr)
    m_pw = PiecewiseLinearCalibrator(init_alpha=0.08, init_c=0.5).fit(p_tr, r_tr)
    m_gam = LowCapacityGAMCalibrator(alpha_ridge=5.0).fit(p_tr, r_tr)
    m_2d = Bilinear2DCalibrator(alpha_ridge=5.0).fit(p_tr, y_champ_oof, r_tr)

    # Orthogonal secondary model
    pw_tr_pred = m_pw.predict(p_tr)
    r_rem_tr = r_tr - pw_tr_pred
    m_orth_ridge = Ridge(alpha=10.0, fit_intercept=False).fit(X_orth_tr, r_rem_tr)

    # 4. Generate predictions
    g_pw_b = m_pw.predict(p_bench)
    g_orth_b = m_orth_ridge.predict(X_orth_b)

    # Negative controls
    corr_rand = generate_random_correction(g_pw_b, seed=42)
    corr_shuff = generate_shuffled_correction(g_pw_b, seed=42)
    p_perm = generate_permuted_pairwise(p_bench, seed=42)
    g_perm = m_pw.predict(p_perm)

    bench_preds = {
        'A': y_champ_b,
        'B': y_champ_b + 0.05 * p_bench,
        'C': y_champ_b + 0.15 * p_bench,
        'D': y_champ_b + alpha_star * p_bench,
        'E': y_champ_b + alpha_shrunk * p_bench,
        'F': y_champ_b + m_spline.predict(p_bench),
        'G': y_champ_b + m_iso.predict(p_bench),
        'H': y_champ_b + g_pw_b,
        'I': y_champ_b + m_gam.predict(p_bench),
        'J': y_champ_b + m_2d.predict(p_bench, y_champ_b),
        'K': y_champ_b + g_pw_b + g_orth_b,
        'L': y_champ_b + corr_rand,
        'M': y_champ_b + corr_shuff,
        'N': y_champ_b + g_perm
    }

    # Save benchmark predictions
    np.savez_compressed(
        "data/stage23/benchmark_predictions.npz",
        p_bench=p_bench,
        y_champ_b=y_champ_b,
        **bench_preds
    )

    print("All 14 benchmark predictions (A through N) generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
