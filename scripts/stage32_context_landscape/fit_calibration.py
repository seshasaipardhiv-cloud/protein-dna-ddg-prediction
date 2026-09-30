"""
Stage 32 — Step 04: Calibrate Predictions, Optimize OOF Shrinkage & Uncertainty
==============================================================================
Calibrates C-TML predictions against Stage 26 OOF residuals, optimizes shrinkage
alpha strictly out-of-fold, fits heteroscedastic uncertainty, and detects novelty.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage32 import (
    ContextLandscapeCalibrator,
    HeteroscedasticUncertaintyModel,
    compute_uncertainty_calibration,
    ContextNoveltyDetector,
)


def main():
    print("=" * 80)
    print("STAGE 32 — STEP 04: FIT CALIBRATION, OOF SHRINKAGE & UNCERTAINTY")
    print("=" * 80)

    os.makedirs("data/stage32", exist_ok=True)
    os.makedirs("results/stage32", exist_ok=True)

    # 1. Load Data
    oof_ctml = np.load("data/stage32/oof_ctml_predictions.npz")
    bench_ctml = np.load("data/stage32/bench_ctml_predictions.npz")

    oof_targets = np.load("data/stage32/oof_targets_and_pairs.npz")
    y_true_train = oof_targets['y_true']
    y_s26_oof = oof_targets['y_s26_oof']
    residuals_train = oof_targets['residuals']

    raw_oof_preds = oof_ctml['oof_composite']
    raw_bench_preds = bench_ctml['bench_composite']

    # 2. Fit Linear Calibration on OOF Residuals
    calibrator = ContextLandscapeCalibrator()
    slope_a, intercept_b = calibrator.fit_calibration(raw_oof_preds, residuals_train)
    print(f"  ✓ Fitted calibration: slope a = {slope_a:.4f}, intercept b = {intercept_b:.4f}")

    cal_oof_preds = calibrator.calibrate(raw_oof_preds)
    cal_bench_preds = calibrator.calibrate(raw_bench_preds)

    # 3. Optimize Shrinkage alpha strictly on OOF
    print("\nOptimizing shrinkage factor alpha on OOF validation folds...")
    alpha_candidates = (0.0, 0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20)
    best_alpha = calibrator.optimize_shrinkage_oof(
        y_true_oof=y_true_train,
        y_s26_oof=y_s26_oof,
        calibrated_oof_preds=cal_oof_preds,
        alpha_candidates=alpha_candidates,
    )
    print(f"  ✓ Optimal OOF alpha: {best_alpha:.4f}")

    # 4. Fit Heteroscedastic Uncertainty Model on OOF
    print("\nFitting heteroscedastic uncertainty model...")
    ctx_train = np.load("data/stage32/complex_context_train.npz")['context_vectors']
    ctx_bench = np.load("data/stage32/complex_context_bench.npz")['context_vectors']

    unc_model = HeteroscedasticUncertaintyModel(in_dim=16, df_student=4.0, seed=42)
    sigmas_oof = unc_model.predict_sigma(ctx_train)
    sigmas_bench = unc_model.predict_sigma(ctx_bench)

    unc_calib = compute_uncertainty_calibration(
        y_true=y_true_train,
        y_pred=y_s26_oof,
        sigma=sigmas_oof,
    )
    print(f"  ✓ Uncertainty ECE: {unc_calib['ece']:.4f}")
    print(f"  ✓ 1-sigma coverage: {unc_calib['cov_1sigma']:.4f} (theoretical ~0.68)")
    print(f"  ✓ 2-sigma coverage: {unc_calib['cov_2sigma']:.4f} (theoretical ~0.95)")

    # 5. Fit Context Novelty Detector
    print("\nEvaluating context and state novelty for benchmark complexes...")
    states_train = np.load("data/stage31/molecular_states_train.npz")['wt_vectors']
    states_bench = np.load("data/stage31/molecular_states_bench.npz")['wt_vectors']

    novelty_det = ContextNoveltyDetector()
    novelty_det.fit_training_distribution(ctx_train, states_train)

    novelty_records = []
    meta_bench = pd.read_parquet("data/stage32/context_meta_bench.parquet")

    for i in range(len(ctx_bench)):
        d_ctx, d_state, tier = novelty_det.compute_novelty(ctx_bench[i], states_bench[i])
        novelty_records.append({
            'index': i,
            'canonical_mutation_key': meta_bench['canonical_mutation_key'].iloc[i],
            'pdb_id': meta_bench['pdb_id'].iloc[i],
            'context_distance': d_ctx,
            'state_distance': d_state,
            'novelty_tier': tier,
            'predictive_sigma': sigmas_bench[i],
        })

    df_novelty = pd.DataFrame(novelty_records)
    df_novelty.to_csv("results/stage32/stage32_context_novelty.csv", index=False)
    print(f"  ✓ Saved context novelty report: {len(df_novelty)} mutations")
    print(f"    Support breakdown: {dict(df_novelty['novelty_tier'].value_counts())}")

    # Save uncertainty CSV
    df_unc = pd.DataFrame({
        'index': range(len(sigmas_bench)),
        'pdb_id': meta_bench['pdb_id'].values,
        'sigma': sigmas_bench,
    })
    df_unc.to_csv("results/stage32/stage32_uncertainty.csv", index=False)

    # Save models metadata
    models_dict = {
        'calibration_slope_a': float(slope_a),
        'calibration_intercept_b': float(intercept_b),
        'best_alpha_oof': float(best_alpha),
        'uncertainty_ece': float(unc_calib['ece']),
        'coverage_1sigma': float(unc_calib['cov_1sigma']),
        'coverage_2sigma': float(unc_calib['cov_2sigma']),
    }
    with open("data/stage32/calibration_and_uncertainty_models.json", "w") as f:
        json.dump(models_dict, f, indent=2)

    # Save calibrated benchmark predictions for downstream pipeline
    np.savez_compressed(
        "data/stage32/calibrated_benchmark_predictions.npz",
        cal_bench_preds=cal_bench_preds,
        sigmas_bench=sigmas_bench,
        best_alpha=best_alpha,
    )

    print("\nStep 04 completed successfully.\n")


if __name__ == "__main__":
    main()
