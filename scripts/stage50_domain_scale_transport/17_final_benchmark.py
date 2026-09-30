"""
Stage 50 - Step 17: Final Frozen Benchmark Evaluation
Implements Section 17 & 18:
  - Gate check: Strictly refuses to execute unless STAGE50_FROZEN_CONFIG.json exists
    and has BENCHMARK_FROZEN == true.
  - Evaluates the single pre-registered Stage 50 pipeline on the Frozen Benchmark:
      N = 976, 93 unseen PDB complexes, SST = 1444.0118.
  - Zero post-hoc selection or hyperparameter tuning.
  - Computes:
      Capital R2 = 1 - SSE / 1444.0118
      SSE, MAE, RMSE, Pearson r
      Delta R2 vs Stage 41, Delta SSE vs Stage 41
      Delta R2 vs Stage 47, Delta SSE vs Stage 47
  - Saves results/stage50/STAGE50_PREDICTIONS.csv
  - Saves results/stage50/stage50_benchmark_metrics.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import (
    STAGE50_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    STAGE49_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)

def run_final_benchmark():
    print("=" * 80)
    print("STAGE 50 - STEP 17: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Gate Check: STAGE50_FROZEN_CONFIG.json
    config_path = STAGE50_RESULTS_DIR / "STAGE50_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(f"FATAL: Frozen config file not found: {config_path}. Evaluation aborted.")

    with open(config_path, "r") as f:
        frozen_cfg = json.load(f)

    if not frozen_cfg.get("BENCHMARK_FROZEN", False):
        raise RuntimeError("FATAL: BENCHMARK_FROZEN is not true in STAGE50_FROZEN_CONFIG.json. Evaluation aborted.")

    print("[GATE CHECK PASSED] STAGE50_FROZEN_CONFIG.json verified with BENCHMARK_FROZEN = true.")
    selected_pipe = frozen_cfg["selected_champion_pipeline"]
    print(f"Executing Pre-Registered Champion: Candidate {selected_pipe['candidate_id']} ({selected_pipe['candidate_name']})")

    # 2. Load Benchmark Data
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    s47_df = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    s48_df = pd.read_csv(PROJECT_ROOT / "results" / "stage48" / "STAGE48_PREDICTIONS.csv")
    s49_df = pd.read_csv(PROJECT_ROOT / "results" / "stage49" / "STAGE49_PREDICTIONS.csv")
    assert len(s41_df) == BENCHMARK_N, f"Row count mismatch: {len(s41_df)} vs {BENCHMARK_N}"

    y_true_bm = s41_df["y_true"].values.astype(np.float64)
    y_s41_bm = s41_df["y_stage41"].values.astype(np.float64)
    y_s47_bm = s47_df["y_stage47"].values.astype(np.float64)
    y_s48_bm = s48_df["y_stage48"].values.astype(np.float64)
    y_s49_bm = s49_df["y_stage49"].values.astype(np.float64)
    cids_bm = s41_df["complex_id"].values

    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    X_bm_feat = data48["X_bm_A"][:, [0, 1, 2]] # CN, ON, NP

    # 3. Load Frozen Parameters
    q_ref_data = np.load(STAGE50_RESULTS_DIR / "stage50_frozen_quantile_reference.npz", allow_pickle=True)
    sorted_abs_c_tr = q_ref_data["sorted_abs_c_tr"]
    b1_opt = float(q_ref_data["b1_opt"])
    b2_opt = float(q_ref_data["b2_opt"])
    spec_coefs = np.array(selected_pipe["specialist_model"]["coefficients"], dtype=np.float64)
    spec_intercept = float(selected_pipe["specialist_model"]["intercept"])
    proj_coeffs = np.array(selected_pipe["orthogonalization"]["projection_coefficients"], dtype=np.float64)

    # 4. Apply Frozen Transformations on Benchmark Inputs
    # Step A: Orthogonalize
    X_bm_res = X_bm_feat - y_s41_bm[:, None] @ proj_coeffs

    # Step B: Raw Specialist Prediction
    c_bm = X_bm_res @ spec_coefs + spec_intercept

    # Step C: Quantile Rank Mapping against training reference
    abs_c_bm = np.abs(c_bm)
    q_bm = np.searchsorted(sorted_abs_c_tr, abs_c_bm) / len(sorted_abs_c_tr)
    sign_bm = np.sign(c_bm)

    # Step D: Contact Correction
    contact_correction_bm = sign_bm * (b1_opt * q_bm + b2_opt * (q_bm ** 2))

    # Step E: Final Stage 50 Predictions
    y_stage50_bm = y_s41_bm + contact_correction_bm

    # 5. Compute Benchmark Metrics
    m50 = compute_metrics(y_true_bm, y_stage50_bm)
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)
    m48 = compute_metrics(y_true_bm, y_s48_bm)
    m49 = compute_metrics(y_true_bm, y_s49_bm)

    delta_sse_50_41 = m50["sse"] - m41["sse"]
    delta_r2_50_41 = m50["r2"] - m41["r2"]
    delta_sse_50_47 = m50["sse"] - m47["sse"]
    delta_r2_50_47 = m50["r2"] - m47["r2"]
    delta_sse_50_48 = m50["sse"] - m48["sse"]
    delta_r2_50_48 = m50["r2"] - m48["r2"]
    delta_sse_50_49 = m50["sse"] - m49["sse"]
    delta_r2_50_49 = m50["r2"] - m49["r2"]

    print("\n" + "=" * 80)
    print(f"STAGE 50 FROZEN BENCHMARK RESULTS (N={BENCHMARK_N}, SST={BENCHMARK_SST})")
    print("=" * 80)
    print(f"  Stage 50 Capital R2: {m50['r2']:.6f}")
    print(f"  Stage 50 SSE:        {m50['sse']:.4f}")
    print(f"  Stage 50 MAE:        {m50['mae']:.4f}")
    print(f"  Stage 50 RMSE:       {m50['rmse']:.4f}")
    print(f"  Stage 50 Pearson r:  {m50['pearson_r']:.4f}")
    print("-" * 80)
    print(f"  Deltas vs Stage 41 (Validated Champion R2={STAGE41_CHAMPION['r2']:.6f}, SSE={STAGE41_CHAMPION['sse']:.4f}):")
    print(f"    Delta R2:  {delta_r2_50_41:+.6f}")
    print(f"    Delta SSE: {delta_sse_50_41:+.4f}")
    print(f"  Deltas vs Stage 47 (Provisional Champion R2={TARGET_R2:.6f}, SSE={TARGET_SSE:.4f}):")
    print(f"    Delta R2:  {delta_r2_50_47:+.6f}")
    print(f"    Delta SSE: {delta_sse_50_47:+.4f}")
    print(f"  Deltas vs Stage 48 (NO_IMP Ref R2={m48['r2']:.6f}, SSE={m48['sse']:.4f}):")
    print(f"    Delta R2:  {delta_r2_50_48:+.6f}")
    print(f"    Delta SSE: {delta_sse_50_48:+.4f}")
    print(f"  Deltas vs Stage 49 (NO_IMP Ref R2={m49['r2']:.6f}, SSE={m49['sse']:.4f}):")
    print(f"    Delta R2:  {delta_r2_50_49:+.6f}")
    print(f"    Delta SSE: {delta_sse_50_49:+.4f}")
    print("-" * 80)

    # 6. Success Check
    beats_stage47_numerical = (m50["r2"] > TARGET_R2) and (m50["sse"] < TARGET_SSE)
    beats_stage41 = (m50["r2"] > m41["r2"]) and (m50["sse"] < m41["sse"])
    print(f"  Beats Stage 41 (Validated Baseline):    {beats_stage41}")
    print(f"  Beats Stage 47 (Provisional Reference): {beats_stage47_numerical}")

    # 7. Save Predictions Table
    df_bm_out = pd.DataFrame({
        "mutation_id": s41_df["mutation_id"].values if "mutation_id" in s41_df else np.arange(BENCHMARK_N),
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "y_stage48": y_s48_bm,
        "y_stage49": y_s49_bm,
        "c_raw": c_bm,
        "quantile_rank": q_bm,
        "contact_correction": contact_correction_bm,
        "y_stage50": y_stage50_bm,
        "residual_stage50": y_true_bm - y_stage50_bm
    })
    out_preds_csv = STAGE50_RESULTS_DIR / "STAGE50_PREDICTIONS.csv"
    df_bm_out.to_csv(out_preds_csv, index=False)
    print(f"\n[OK] Predictions saved to: {out_preds_csv}")

    # 8. Save Benchmark Metrics Summary
    benchmark_metrics_summary = {
        "stage": 50,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "benchmark_sst": BENCHMARK_SST,
        "metrics_stage50": m50,
        "metrics_stage41": m41,
        "metrics_stage47": m47,
        "metrics_stage48": m48,
        "metrics_stage49": m49,
        "deltas_vs_stage41": {
            "delta_r2": delta_r2_50_41,
            "delta_sse": delta_sse_50_41,
            "delta_mae": m50["mae"] - m41["mae"],
            "delta_rmse": m50["rmse"] - m41["rmse"],
            "delta_pearson_r": m50["pearson_r"] - m41["pearson_r"]
        },
        "deltas_vs_stage47": {
            "delta_r2": delta_r2_50_47,
            "delta_sse": delta_sse_50_47,
            "delta_mae": m50["mae"] - m47["mae"],
            "delta_rmse": m50["rmse"] - m47["rmse"],
            "delta_pearson_r": m50["pearson_r"] - m47["pearson_r"]
        },
        "deltas_vs_stage48": {
            "delta_r2": delta_r2_50_48,
            "delta_sse": delta_sse_50_48
        },
        "deltas_vs_stage49": {
            "delta_r2": delta_r2_50_49,
            "delta_sse": delta_sse_50_49
        },
        "success_status": {
            "beats_stage41": beats_stage41,
            "beats_stage47": beats_stage47_numerical
        }
    }
    out_metrics_json = STAGE50_RESULTS_DIR / "stage50_benchmark_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(benchmark_metrics_summary, f, indent=2)

    print(f"[OK] Benchmark Metrics saved to: {out_metrics_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_final_benchmark()
