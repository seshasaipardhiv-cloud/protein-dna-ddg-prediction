"""
Stage 31 — Step 04: Calibration, Uncertainty & State Novelty Detection
======================================================================
1. Fits energy difference calibration mappings strictly on Training OOF data (N=850).
2. Tunes potential-residual fusion shrinkage alpha strictly on Training OOF data.
3. Fits heteroscedastic uncertainty estimator and computes calibration metrics (ECE).
4. Computes state-space and transformation-space novelty for all benchmark mutations.
5. Saves calibration models and results to data/stage31/ and results/stage31/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage31 import (
    EnergyDifferenceCalibrator,
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
    StateNoveltyDetector,
    fuse_stage26_with_state_potential,
    compute_metrics,
)


def main():
    print("=" * 80)
    print("STAGE 31 — STEP 04: CALIBRATION, UNCERTAINTY & STATE NOVELTY")
    print("=" * 80)

    os.makedirs("data/stage31", exist_ok=True)
    os.makedirs("results/stage31", exist_ok=True)

    # 1. Load data
    oof_targets = np.load("data/stage31/oof_targets_and_pairs.npz")
    y_true_train = oof_targets['y_true']
    y_s26_train = oof_targets['y_s26_oof']
    residuals_train = oof_targets['residuals']

    pot_oof = np.load("data/stage31/oof_potential_predictions.npz")
    oof_delta_phi = pot_oof['oof_delta_phi']
    oof_delta_psi = pot_oof['oof_delta_psi']
    z_wt_train = pot_oof['z_wt_train']
    z_mut_train = pot_oof['z_mut_train']

    pot_bench = np.load("data/stage31/bench_potential_predictions.npz")
    bench_delta_phi = pot_bench['bench_delta_phi']
    bench_delta_psi = pot_bench['bench_delta_psi']
    z_wt_bench = pot_bench['z_wt_bench']
    z_mut_bench = pot_bench['z_mut_bench']

    meta_bench = pd.read_parquet("data/stage30/transformation_meta_bench.parquet")

    # Baseline Stage 26 OOF metrics
    base_m = compute_metrics(y_true_train, y_s26_train)
    print(f"Baseline Stage 26 OOF: SSE={base_m['sse']:.4f}, R2={base_m['r2']:.4f}, MAE={base_m['mae']:.4f}")

    # 2. Energy Difference Calibration on Training OOF
    print("\nFitting Energy Difference Calibration on Training OOF...")
    calibrator = EnergyDifferenceCalibrator(mode="linear")
    calibrator.fit_oof(oof_delta_phi, y_true_train)
    print(f"  Fitted Linear Calibration: slope={calibrator.slope:.4f}, intercept={calibrator.intercept:.4f}")

    oof_calibrated_pure = calibrator.calibrate(oof_delta_phi)
    m_cal_pure = compute_metrics(y_true_train, oof_calibrated_pure)
    print(f"  Calibrated Pure Potential OOF: SSE={m_cal_pure['sse']:.4f}, R2={m_cal_pure['r2']:.4f}, MAE={m_cal_pure['mae']:.4f}")

    # 3. Tuning Fusion Shrinkage Alpha on Training OOF
    print("\nTuning Stage 26 + Potential Residual Shrinkage Alpha on Training OOF...")
    alphas = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
    best_alpha = 0.0
    best_sse = base_m['sse']
    fusion_grid = []

    for a in alphas:
        y_cand_oof = y_s26_train + a * oof_delta_psi
        m = compute_metrics(y_true_train, y_cand_oof)
        delta_sse = m['sse'] - base_m['sse']
        fusion_grid.append({
            'alpha': a,
            'sse': m['sse'],
            'r2': m['r2'],
            'mae': m['mae'],
            'rmse': m['rmse'],
            'pearson_r': m['pearson_r'],
            'delta_sse': delta_sse,
        })
        if m['sse'] < best_sse:
            best_sse = m['sse']
            best_alpha = a

    df_grid = pd.DataFrame(fusion_grid)
    print(df_grid.to_string(index=False))
    print(f"Optimal OOF alpha: {best_alpha} (SSE={best_sse:.4f}, baseline={base_m['sse']:.4f})")

    # 4. Fit Heteroscedastic Uncertainty Model
    print("\nFitting Heteroscedastic Uncertainty Estimator...")
    z_diff_train = z_mut_train - z_wt_train
    unc_model = HeteroscedasticUncertaintyModel(latent_dim=32, df_t=4.0, seed=42)

    train_sigmas = unc_model.predict_sigma(z_diff_train)
    calib_stats = compute_uncertainty_calibration(y_true_train, oof_delta_phi, train_sigmas)
    print(f"  Uncertainty Calibration: 1-sigma coverage={calib_stats['coverage_1_sigma']*100:.1f}%, ECE={calib_stats['expected_calibration_error']:.4f}")

    # Benchmark uncertainty
    z_diff_bench = z_mut_bench - z_wt_bench
    bench_sigmas = unc_model.predict_sigma(z_diff_bench)

    df_unc = meta_bench.copy()
    df_unc['predicted_sigma'] = bench_sigmas
    df_unc.to_csv("results/stage31/stage31_uncertainty.csv", index=False)
    print("  ✓ Saved results/stage31/stage31_uncertainty.csv")

    # 5. State-Space Novelty Detection
    print("\nComputing State-Space Novelty for Benchmark Mutations...")
    detector = StateNoveltyDetector()
    detector.fit_training_states(z_wt_train, z_diff_train)
    print(f"  Training State Distance Percentiles: p33={detector.p33:.3f}, p66={detector.p66:.3f}, p95={detector.p95:.3f}")

    state_dists = []
    trans_dists = []
    tiers = []

    for i in range(len(meta_bench)):
        ds, dt, tier = detector.compute_novelty(z_wt_bench[i], z_diff_bench[i])
        state_dists.append(ds)
        trans_dists.append(dt)
        tiers.append(tier)

    df_nov = meta_bench.copy()
    df_nov['state_distance'] = state_dists
    df_nov['transformation_distance'] = trans_dists
    df_nov['support_tier'] = tiers
    df_nov.to_csv("results/stage31/stage31_state_novelty.csv", index=False)
    print("  ✓ Saved results/stage31/stage31_state_novelty.csv")
    print("\nBenchmark State Support Tier Distribution:")
    print(pd.Series(tiers).value_counts())

    # 6. Save Calibrated Model Parameters
    calib_params = {
        'linear_slope': calibrator.slope,
        'linear_intercept': calibrator.intercept,
        'optimal_oof_alpha': float(best_alpha),
        'best_oof_sse': float(best_sse),
        'baseline_oof_sse': float(base_m['sse']),
        'mean_benchmark_sigma': float(np.mean(bench_sigmas)),
        'ece': calib_stats['expected_calibration_error'],
        'p33_cutoff': detector.p33,
        'p66_cutoff': detector.p66,
        'p95_cutoff': detector.p95,
    }
    with open("data/stage31/calibration_and_uncertainty_models.json", "w") as fp:
        json.dump(calib_params, fp, indent=2)
    print("  ✓ Saved data/stage31/calibration_and_uncertainty_models.json")

    print("\nStep 04 completed successfully.\n")


if __name__ == "__main__":
    main()
