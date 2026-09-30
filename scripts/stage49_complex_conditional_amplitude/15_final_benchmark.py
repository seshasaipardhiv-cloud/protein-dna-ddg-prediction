"""
Stage 49 - Step 15: Final Frozen Benchmark Evaluation
Implements Section 18 & 19:
  - Gate check: Strictly refuses to execute unless results/stage49/STAGE49_FROZEN_CONFIG.json
    exists and has BENCHMARK_FROZEN == true.
  - Evaluates the single pre-registered Stage 49 pipeline on the Frozen Benchmark:
      N = 976, 93 unseen PDB complexes, SST = 1444.0118.
  - Zero post-hoc selection or hyperparameter tuning.
  - Computes:
      Capital R2 = 1 - SSE / 1444.0118
      SSE, MAE, RMSE, Pearson r
      Delta R2 vs Stage 41, Delta SSE vs Stage 41
      Delta R2 vs Stage 47, Delta SSE vs Stage 47
  - Saves results/stage49/STAGE49_PREDICTIONS.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import (
    STAGE49_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)

def run_final_benchmark():
    print("=" * 80)
    print("STAGE 49 - STEP 15: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Gate Check: STAGE49_FROZEN_CONFIG.json
    config_path = STAGE49_RESULTS_DIR / "STAGE49_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(f"FATAL: Frozen config file not found: {config_path}. Evaluation aborted.")

    with open(config_path, "r") as f:
        frozen_cfg = json.load(f)

    if not frozen_cfg.get("BENCHMARK_FROZEN", False):
        raise RuntimeError("FATAL: BENCHMARK_FROZEN is not true in STAGE49_FROZEN_CONFIG.json. Evaluation aborted.")

    print("[GATE CHECK PASSED] STAGE49_FROZEN_CONFIG.json verified with BENCHMARK_FROZEN = true.")
    selected_pipe = frozen_cfg["selected_champion_pipeline"]
    print(f"Executing Pre-Registered Champion: Candidate {selected_pipe['candidate_id']} ({selected_pipe['candidate_name']})")

    # 2. Load Benchmark Data
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    s47_df = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    s48_df = pd.read_csv(PROJECT_ROOT / "results" / "stage48" / "STAGE48_PREDICTIONS.csv")
    assert len(s41_df) == BENCHMARK_N, f"Row count mismatch: {len(s41_df)} vs {BENCHMARK_N}"

    y_true_bm = s41_df["y_true"].values.astype(np.float64)
    y_s41_bm = s41_df["y_stage41"].values.astype(np.float64)
    y_s47_bm = s47_df["y_stage47"].values.astype(np.float64)
    y_s48_bm = s48_df["y_stage48"].values.astype(np.float64)
    cids_bm = s41_df["complex_id"].values

    data48 = np.load(PROJECT_ROOT / "results" / "stage48" / "stage48_contact_features.npz", allow_pickle=True)
    X_bm_feat = data48["X_bm_A"][:, [0, 1, 2]] # CN, ON, NP

    desc_data = np.load(STAGE49_RESULTS_DIR / "stage49_complex_descriptors.npz", allow_pickle=True)
    X_cmplx_bm = desc_data["X_cmplx_bm"]
    cids_cmplx_bm = desc_data["cids_cmplx_bm"]

    # 3. Apply Frozen Pipeline Transformations
    # (a) Orthogonalization
    proj_coeffs = np.array(selected_pipe["orthogonalization"]["projection_coeffs"], dtype=np.float64)
    X_bm_res = X_bm_feat - y_s41_bm[:, None] @ proj_coeffs

    # (b) Contact Specialist Prediction
    spec_coefs = np.array(selected_pipe["specialist_model"]["coefficients"], dtype=np.float64)
    spec_intercept = float(selected_pipe["specialist_model"]["intercept"])
    c_bm = X_bm_res @ spec_coefs + spec_intercept

    # (c) Amplitude Meta-Model Prediction
    meta_mean = np.array(selected_pipe["amplitude_meta_model"]["scaler_mean"], dtype=np.float64)
    meta_scale = np.array(selected_pipe["amplitude_meta_model"]["scaler_scale"], dtype=np.float64)
    meta_coefs = np.array(selected_pipe["amplitude_meta_model"]["meta_coefficients"], dtype=np.float64)
    meta_intercept = float(selected_pipe["amplitude_meta_model"]["meta_intercept"])

    X_cmplx_bm_s = (X_cmplx_bm - meta_mean) / (meta_scale + 1e-8)
    beta_pred_bm_cmplx = X_cmplx_bm_s @ meta_coefs + meta_intercept

    # Map complex amplitude to mutation rows
    cid_beta_map = {cid: beta_pred_bm_cmplx[i] for i, cid in enumerate(cids_cmplx_bm)}
    beta_pred_bm_mut = np.array([cid_beta_map[cid] for cid in cids_bm], dtype=np.float64)

    # Final Contact Correction
    contact_correction_bm = beta_pred_bm_mut * c_bm

    # Final Stage 49 Predictions
    y_stage49_bm = y_s41_bm + contact_correction_bm

    # 4. Compute Benchmark Metrics
    m49 = compute_metrics(y_true_bm, y_stage49_bm)
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)
    m48 = compute_metrics(y_true_bm, y_s48_bm)

    delta_sse_49_41 = m49["sse"] - m41["sse"]
    delta_r2_49_41 = m49["r2"] - m41["r2"]
    delta_sse_49_47 = m49["sse"] - m47["sse"]
    delta_r2_49_47 = m49["r2"] - m47["r2"]
    delta_sse_49_48 = m49["sse"] - m48["sse"]
    delta_r2_49_48 = m49["r2"] - m48["r2"]

    print("\n" + "=" * 80)
    print(f"STAGE 49 FROZEN BENCHMARK RESULTS (N={BENCHMARK_N}, SST={BENCHMARK_SST})")
    print("=" * 80)
    print(f"  Stage 49 Capital R2: {m49['r2']:.6f}")
    print(f"  Stage 49 SSE:        {m49['sse']:.4f}")
    print(f"  Stage 49 MAE:        {m49['mae']:.4f}")
    print(f"  Stage 49 RMSE:       {m49['rmse']:.4f}")
    print(f"  Stage 49 Pearson r:  {m49['pearson_r']:.4f}")
    print("-" * 80)
    print(f"  Deltas vs Stage 41 (Validated Champion R2={STAGE41_CHAMPION['r2']:.6f}, SSE={STAGE41_CHAMPION['sse']:.4f}):")
    print(f"    Delta R2:  {delta_r2_49_41:+.6f}")
    print(f"    Delta SSE: {delta_sse_49_41:+.4f}")
    print(f"  Deltas vs Stage 47 (Provisional Champion R2={TARGET_R2:.6f}, SSE={TARGET_SSE:.4f}):")
    print(f"    Delta R2:  {delta_r2_49_47:+.6f}")
    print(f"    Delta SSE: {delta_sse_49_47:+.4f}")
    print(f"  Deltas vs Stage 48 (NO_IMPROVEMENT Reference R2={m48['r2']:.6f}, SSE={m48['sse']:.4f}):")
    print(f"    Delta R2:  {delta_r2_49_48:+.6f}")
    print(f"    Delta SSE: {delta_sse_49_48:+.4f}")
    print("-" * 80)

    # 5. Success Check
    beats_stage47_numerical = (m49["r2"] > TARGET_R2) and (m49["sse"] < TARGET_SSE)
    beats_stage41 = (m49["r2"] > m41["r2"]) and (m49["sse"] < m41["sse"])
    print(f"  Beats Stage 41 (Validated Baseline):    {beats_stage41}")
    print(f"  Beats Stage 47 (Provisional Reference): {beats_stage47_numerical}")

    # 6. Save Predictions Table
    df_bm_out = pd.DataFrame({
        "mutation_id": s41_df["mutation_id"].values if "mutation_id" in s41_df else np.arange(BENCHMARK_N),
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "y_stage48": y_s48_bm,
        "beta_pred": beta_pred_bm_mut,
        "contact_correction": contact_correction_bm,
        "y_stage49": y_stage49_bm,
        "residual_stage49": y_true_bm - y_stage49_bm
    })
    out_preds_csv = STAGE49_RESULTS_DIR / "STAGE49_PREDICTIONS.csv"
    df_bm_out.to_csv(out_preds_csv, index=False)
    print(f"\n[OK] Predictions saved to: {out_preds_csv}")

    # 7. Save Benchmark Metrics Summary
    benchmark_metrics_summary = {
        "stage": 49,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "benchmark_sst": BENCHMARK_SST,
        "metrics_stage49": m49,
        "metrics_stage41": m41,
        "metrics_stage47": m47,
        "metrics_stage48": m48,
        "deltas_vs_stage41": {
            "delta_r2": delta_r2_49_41,
            "delta_sse": delta_sse_49_41,
            "delta_mae": m49["mae"] - m41["mae"],
            "delta_rmse": m49["rmse"] - m41["rmse"],
            "delta_pearson_r": m49["pearson_r"] - m41["pearson_r"]
        },
        "deltas_vs_stage47": {
            "delta_r2": delta_r2_49_47,
            "delta_sse": delta_sse_49_47,
            "delta_mae": m49["mae"] - m47["mae"],
            "delta_rmse": m49["rmse"] - m47["rmse"],
            "delta_pearson_r": m49["pearson_r"] - m47["pearson_r"]
        },
        "deltas_vs_stage48": {
            "delta_r2": delta_r2_49_48,
            "delta_sse": delta_sse_49_48
        },
        "success_status": {
            "beats_stage41": beats_stage41,
            "beats_stage47": beats_stage47_numerical
        }
    }
    out_metrics_json = STAGE49_RESULTS_DIR / "stage49_benchmark_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(benchmark_metrics_summary, f, indent=2)

    print(f"[OK] Benchmark Metrics saved to: {out_metrics_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_final_benchmark()
