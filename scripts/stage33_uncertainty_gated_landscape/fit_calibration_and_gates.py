"""
Stage 33 — Step 04: Fit Calibration & Dual-Gate Optimization
=============================================================
Tunes gate hyperparameters (tau_nov, beta_unc, delta_clip) on training OOF folds,
computes dual-gated bounded residuals, fits linear calibration, and optimizes
shrinkage alpha strictly out-of-fold.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage33 import (
    DualGatedCouplingEngine,
    GatedLandscapeCalibrator,
)


def main():
    print("=" * 80)
    print("STAGE 33 — STEP 04: FIT CALIBRATION & DUAL-GATE OPTIMIZATION")
    print("=" * 80)

    os.makedirs("data/stage33", exist_ok=True)
    os.makedirs("results/stage33", exist_ok=True)

    # 1. Load Data
    oof_pot = np.load("data/stage33/oof_potentials.npz")
    bench_pot = np.load("data/stage33/bench_potentials.npz")
    d_phi_oof = oof_pot['delta_phi']
    d_phi_bench = bench_pot['delta_phi']

    gf_train = np.load("data/stage33/gated_features_train.npz")
    gf_bench = np.load("data/stage33/gated_features_bench.npz")

    d_nov_tr = gf_train['d_nov']
    sigma_sq_tr = gf_train['sigma_sq']
    f_int_tr = gf_train['f_interface']

    d_nov_be = gf_bench['d_nov']
    sigma_sq_be = gf_bench['sigma_sq']
    f_int_be = gf_bench['f_interface']

    oof_targets = np.load("data/stage33/oof_targets_and_pairs.npz")
    y_true_tr = oof_targets['y_true']
    y_s26_oof = oof_targets['y_s26_oof']
    residuals_tr = oof_targets['residuals']

    # 2. Select Gate Hyperparameters via OOF Grid Search
    print("Optimizing dual-gate hyperparameters on training OOF folds...")
    best_tau = 2.0
    best_beta = 1.0
    best_clip = 1.25
    best_gate_sse = 1e9

    for tau in [1.5, 2.0, 2.5]:
        for beta in [0.5, 1.0, 2.0]:
            for clip_val in [0.75, 1.0, 1.25]:
                engine = DualGatedCouplingEngine(
                    tau_nov=tau,
                    temp_nov=0.5,
                    beta_unc=beta,
                    delta_clip=clip_val,
                    kappa_interface=0.15,
                )
                res_dict = engine.compute_batch(
                    delta_phi_batch=d_phi_oof,
                    d_nov_batch=d_nov_tr,
                    sigma_sq_batch=sigma_sq_tr,
                    f_interface_batch=f_int_tr,
                )
                r_cand = res_dict['r_gated']
                # Test residual alignment
                corr = np.corrcoef(residuals_tr, r_cand)[0, 1] if np.std(r_cand) > 1e-6 else 0.0
                cand_sse = np.sum((residuals_tr - r_cand * 0.1) ** 2)
                if cand_sse < best_gate_sse:
                    best_gate_sse = cand_sse
                    best_tau = tau
                    best_beta = beta
                    best_clip = clip_val

    print(f"  ✓ Optimal gate parameters: tau_nov={best_tau}, beta_unc={best_beta}, delta_clip={best_clip} kcal/mol")

    # 3. Instantiate Optimal Dual-Gated Coupling Engine
    best_engine = DualGatedCouplingEngine(
        tau_nov=best_tau,
        temp_nov=0.5,
        beta_unc=best_beta,
        delta_clip=best_clip,
        kappa_interface=0.15,
    )

    oof_eval = best_engine.compute_batch(
        delta_phi_batch=d_phi_oof,
        d_nov_batch=d_nov_tr,
        sigma_sq_batch=sigma_sq_tr,
        f_interface_batch=f_int_tr,
    )
    raw_gated_oof = oof_eval['r_gated']

    bench_eval = best_engine.compute_batch(
        delta_phi_batch=d_phi_bench,
        d_nov_batch=d_nov_be,
        sigma_sq_batch=sigma_sq_be,
        f_interface_batch=f_int_be,
    )
    raw_gated_bench = bench_eval['r_gated']

    # 4. Fit Linear Calibration on OOF Residuals
    calibrator = GatedLandscapeCalibrator()
    slope_a, intercept_b = calibrator.fit_calibration(raw_gated_oof, residuals_tr)
    print(f"  ✓ Fitted calibration: slope a = {slope_a:.4f}, intercept b = {intercept_b:.4f}")

    cal_gated_oof = calibrator.calibrate(raw_gated_oof)
    cal_gated_bench = calibrator.calibrate(raw_gated_bench)

    # 5. Optimize Shrinkage alpha strictly on OOF
    print("Optimizing shrinkage factor alpha on OOF validation folds...")
    alpha_candidates = (0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20)
    best_alpha = calibrator.optimize_shrinkage_oof(
        y_true_oof=y_true_tr,
        y_s26_oof=y_s26_oof,
        calibrated_gated_oof=cal_gated_oof,
        alpha_candidates=alpha_candidates,
    )
    print(f"  ✓ Optimal OOF alpha: {best_alpha:.4f}")

    # 6. Save Model Parameters and Calibrated Benchmark Predictions
    gate_models = {
        'tau_nov': float(best_tau),
        'temp_nov': 0.5,
        'beta_unc': float(best_beta),
        'delta_clip': float(best_clip),
        'kappa_interface': 0.15,
        'calibration_slope_a': float(slope_a),
        'calibration_intercept_b': float(intercept_b),
        'best_alpha_oof': float(best_alpha),
        'mean_bench_g_novelty': float(np.mean(bench_eval['g_novelty'])),
        'mean_bench_g_uncertainty': float(np.mean(bench_eval['g_uncertainty'])),
    }
    with open("data/stage33/calibration_and_gate_models.json", "w") as f:
        json.dump(gate_models, f, indent=2)

    np.savez_compressed(
        "data/stage33/calibrated_benchmark_predictions.npz",
        cal_gated_bench=cal_gated_bench,
        raw_gated_bench=raw_gated_bench,
        g_novelty_bench=bench_eval['g_novelty'],
        g_uncertainty_bench=bench_eval['g_uncertainty'],
        clipped_phi_bench=bench_eval['clipped_phi'],
        best_alpha=best_alpha,
    )

    print(f"  ✓ Benchmark G_novelty mean: {np.mean(bench_eval['g_novelty']):.4f} (range [{np.min(bench_eval['g_novelty']):.4f}, {np.max(bench_eval['g_novelty']):.4f}])")
    print(f"  ✓ Benchmark G_uncertainty mean: {np.mean(bench_eval['g_uncertainty']):.4f}")
    print("\nStep 04 completed successfully.\n")


if __name__ == "__main__":
    main()
