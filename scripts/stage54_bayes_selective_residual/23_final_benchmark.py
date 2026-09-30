"""
Stage 54 - Step 23: Final Frozen Benchmark Evaluation
Executes exactly one benchmark evaluation under strict governance:
  - Verifies that STAGE54_FROZEN_CONFIG.json exists and all development tests passed.
  - Updates BENCHMARK_ACCESS_LOG.json to authorized.
  - Applies winning Stage 54 pipeline trained strictly on all 1180 development mutations:
        y_hat_54 = y_hat_53 + c_selective(x)
  - Computes exact Capital R^2 = 1 - SSE / 1444.0118.
  - Compares ONLY against Stage 53.
Produces:
  - results/stage54/STAGE54_PREDICTIONS.csv
  - results/stage54/stage54_benchmark_metrics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage54 import (
    STAGE54_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    STAGE53_BENCH_R2, STAGE53_BENCH_SSE,
    compute_metrics, log_benchmark_access
)
from src.models.stage54.operator import compute_hierarchical_operator_prior
from src.models.stage54.posterior import (
    fit_predict_contextual_residual, fit_predict_sign_probability,
    calibrate_conformal_intervals, compute_decision_theoretic_correction
)


def run_final_benchmark():
    print("=" * 80)
    print("STAGE 54 - STEP 23: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    config_path = STAGE54_RESULTS_DIR / "STAGE54_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(f"Governance violation: {config_path} does not exist. Freeze first.")

    with open(config_path, "r") as f:
        config = json.load(f)

    if not config["critical_development_tests"]["all_pre_freeze_tests_passed"]:
        print("  CRITICAL SAFETY GATE: Pre-freeze development tests did not pass.")
        print("  Benchmark evaluation ABORTED.")
        return False

    # 1. Authorize benchmark access
    log_benchmark_access(
        script_name="23_final_benchmark.py",
        purpose="Final frozen benchmark evaluation of winning Stage 54 candidate",
        allowed=True
    )

    # 2. Load frozen Stage 53 benchmark predictions and ground truth labels
    df_s53 = pd.read_csv(PROJECT_ROOT / "results" / "stage53" / "STAGE53_PREDICTIONS.csv")
    assert len(df_s53) == BENCHMARK_N, f"Expected {BENCHMARK_N} benchmark rows, got {len(df_s53)}"

    y_true_bm = df_s53["y_true"].values
    y_s53_bm = df_s53["y_pred"].values  # Frozen Stage 53 prediction
    cids_bm = df_s53["complex_id"].values
    mut_ids_bm = df_s53["mutation_id"].values

    m53 = compute_metrics(y_true_bm, y_s53_bm)
    assert np.isclose(m53["sse"], STAGE53_BENCH_SSE, atol=1e-3)
    assert np.isclose(m53["r2"], STAGE53_BENCH_R2, atol=1e-5)

    print(f"  Permanent Project Champion Stage 53 Benchmark: SSE = {m53['sse']:.4f} | R2 = {m53['r2']:.6f} | r = {m53['pearson_r']:.4f}")

    # 3. Load development data and feature signatures
    feat_data = np.load(STAGE54_RESULTS_DIR / "stage54_features.npz", allow_pickle=True)
    X_tr = feat_data["X_tr"]
    X_bm = feat_data["X_bm"]
    wt_tr = feat_data["wt_tr"]
    mut_tr = feat_data["mut_tr"]
    cids_tr = feat_data["cids_tr"]
    e_tr = feat_data["e_tr"]
    wt_bm = feat_data["wt_bm"]
    mut_bm = feat_data["mut_bm"]

    winner_cfg = config["winning_candidate"]
    best_lam = winner_cfg["lambda_safe"]
    best_cmax = winner_cfg["c_max"]
    best_cap = winner_cfg["active_fraction_cap"]
    winner_name = winner_cfg["name"]

    print(f"  Executing pipeline for: {winner_name}")
    print(f"  Parameters: lambda={best_lam:.2f}, C_max={best_cmax:.3f}, Active Cap={best_cap*100:.1f}%")

    # 4. Compute components on benchmark
    # A. Operator prior
    op_res = compute_hierarchical_operator_prior(
        wt_train=wt_tr, mut_train=mut_tr,
        cids_train=cids_tr, e_train=e_tr,
        wt_val=wt_bm, mut_val=mut_bm,
        cids_val=cids_bm, tau=10.0
    )
    mu_op_bm = op_res["mu_shrunk"]
    support_bm = op_res["sample_support"]

    # B. Contextual model
    ctx_res = fit_predict_contextual_residual(
        X_train=X_tr, e_train=e_tr,
        X_val=X_bm, alpha=25.0
    )
    mu_ctx_bm = ctx_res["mu_context"]

    # C. Doubly robust fusion
    w_op_bm = np.clip((support_bm / (support_bm + 15.0)), 0.0, 0.85)
    mu_DR_bm = w_op_bm * mu_op_bm + (1.0 - w_op_bm) * mu_ctx_bm

    # D. Sign probability
    sign_res = fit_predict_sign_probability(
        X_train=X_tr, e_train=e_tr,
        X_val=X_bm, C_reg=0.5
    )
    S_sign_bm = sign_res["S_sign"]

    # E. Conformal calibration
    # Calibration pool: training predictions
    train_ctx_pred = fit_predict_contextual_residual(X_train=X_tr, e_train=e_tr, X_val=X_tr, alpha=25.0)["mu_context"]
    conf_res = calibrate_conformal_intervals(
        y_true_cal=e_tr, y_pred_cal=train_ctx_pred,
        mu_test=mu_DR_bm, coverage=0.80
    )
    mu_safe_bm = conf_res["mu_safe"]

    # F. Decision-theoretic gate
    gate_res = compute_decision_theoretic_correction(
        mu_est=mu_DR_bm, mu_safe=mu_safe_bm, sign_score=S_sign_bm,
        lam=best_lam, c_max=best_cmax, sign_thresh=0.05
    )
    c_raw = gate_res["c_final"]
    exp_gains = gate_res["expected_gain"]

    # G. Apply active-fraction selective cap
    n_active_target = int(np.ceil(best_cap * BENCHMARK_N))
    top_indices = np.argsort(exp_gains)[-n_active_target:]
    top_mask = np.zeros(BENCHMARK_N, dtype=bool)
    top_mask[top_indices] = True

    c_selective_bm = np.where(top_mask & (c_raw != 0), c_raw, 0.0)

    # 5. Final Stage 54 Benchmark Prediction
    y_s54_bm = y_s53_bm + c_selective_bm

    # 6. Compute Metrics
    m54 = compute_metrics(y_true_bm, y_s54_bm)

    delta_sse = m54["sse"] - STAGE53_BENCH_SSE
    delta_r2 = m54["r2"] - STAGE53_BENCH_R2

    print("\n" + "=" * 80)
    print("STAGE 54 BENCHMARK RESULTS SUMMARY:")
    print("=" * 80)
    print(f"  Stage 53 Permanent Champion: SSE = {STAGE53_BENCH_SSE:.4f} | R2 = {STAGE53_BENCH_R2:.6f} | r = {m53['pearson_r']:.4f}")
    print(f"  Stage 54 Benchmark Result:   SSE = {m54['sse']:.4f} | R2 = {m54['r2']:.6f} | r = {m54['pearson_r']:.4f}")
    print(f"    Delta SSE vs Stage 53:     {delta_sse:+.4f}")
    print(f"    Delta R2 vs Stage 53:      {delta_r2:+.6f}")
    print(f"    Active mutations:          {int(np.sum(c_selective_bm != 0))}/{BENCHMARK_N} ({np.mean(c_selective_bm != 0)*100:.1f}%)")
    print(f"    Median |correction|:       {float(np.median(np.abs(c_selective_bm))):.5f}")
    print(f"    95th pct |correction|:     {float(np.quantile(np.abs(c_selective_bm), 0.95)):.5f}")
    print(f"    Max |correction|:          {float(np.max(np.abs(c_selective_bm))):.5f}")
    print("=" * 80)

    # 7. Save Predictions
    df_out = pd.DataFrame({
        "mutation_id": mut_ids_bm,
        "complex_id": cids_bm,
        "wild_type": wt_bm,
        "mutant": mut_bm,
        "y_true": y_true_bm,
        "y_stage53": y_s53_bm,
        "c_selective": c_selective_bm,
        "y_pred": y_s54_bm,
        "mu_DR": mu_DR_bm,
        "mu_safe": mu_safe_bm,
        "expected_gain": exp_gains
    })

    out_csv = STAGE54_RESULTS_DIR / "STAGE54_PREDICTIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  [SAVED] {out_csv} ({len(df_out)} rows)")

    # Save benchmark metrics summary
    out_metrics = STAGE54_RESULTS_DIR / "stage54_benchmark_metrics.json"
    with open(out_metrics, "w") as f:
        json.dump({
            "stage": "Stage 54",
            "timestamp_utc": datetime.utcnow().isoformat() + "Z",
            "candidate_name": winner_name,
            "metrics": {
                "sse": m54["sse"],
                "r2": m54["r2"],
                "pearson_r": m54["pearson_r"],
                "mae": m54["mae"],
                "rmse": m54["rmse"]
            },
            "comparisons": {
                "delta_sse_vs_stage53": delta_sse,
                "delta_r2_vs_stage53": delta_r2
            },
            "correction_stats": {
                "active_count": int(np.sum(c_selective_bm != 0)),
                "active_pct": float(np.mean(c_selective_bm != 0) * 100.0),
                "median_abs": float(np.median(np.abs(c_selective_bm))),
                "p95_abs": float(np.quantile(np.abs(c_selective_bm), 0.95)),
                "max_abs": float(np.max(np.abs(c_selective_bm)))
            }
        }, f, indent=2)

    print(f"  [SAVED] {out_metrics}")
    print("=" * 80)
    return True


if __name__ == "__main__":
    run_final_benchmark()
