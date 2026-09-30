"""
Stage 48 - Step 15: Final Frozen Benchmark Evaluation
Implements Section 16 & 17:
  - Gate check: Strictly refuses to execute unless results/stage48/STAGE48_FROZEN_CONFIG.json
    exists and has BENCHMARK_FROZEN == true.
  - Evaluates the single pre-registered Stage 48 candidate pipeline on the Frozen Benchmark:
      N = 976, 93 unseen PDB complexes, SST = 1444.0118.
  - Zero post-hoc selection or parameter adjustment.
  - Computes:
      Capital R2 = 1 - SSE / 1444.0118
      SSE, MAE, RMSE, Pearson r
      Delta R2 vs Stage 41, Delta SSE vs Stage 41
      Delta R2 vs Stage 47, Delta SSE vs Stage 47
  - Saves results/stage48/STAGE48_PREDICTIONS.csv
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage48 import (
    STAGE48_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)

def run_final_benchmark():
    print("=" * 80)
    print("STAGE 48 - STEP 15: FINAL FROZEN BENCHMARK EVALUATION")
    print("=" * 80)

    # 1. Gate Check: STAGE48_FROZEN_CONFIG.json
    config_path = STAGE48_RESULTS_DIR / "STAGE48_FROZEN_CONFIG.json"
    if not config_path.exists():
        raise RuntimeError(f"FATAL: Frozen config file not found: {config_path}. Evaluation aborted.")

    with open(config_path, "r") as f:
        frozen_cfg = json.load(f)

    if not frozen_cfg.get("BENCHMARK_FROZEN", False):
        raise RuntimeError("FATAL: BENCHMARK_FROZEN is not true in STAGE48_FROZEN_CONFIG.json. Evaluation aborted.")

    print("[GATE CHECK PASSED] STAGE48_FROZEN_CONFIG.json verified with BENCHMARK_FROZEN = true.")
    selected_pipe = frozen_cfg["selected_champion_pipeline"]
    print(f"Executing Pre-Registered Champion: Candidate {selected_pipe['candidate_id']} ({selected_pipe['candidate_name']})")

    # 2. Load Benchmark Data
    s41_df = pd.read_csv(PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv")
    s47_df = pd.read_csv(PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv")
    assert len(s41_df) == BENCHMARK_N, f"Row count mismatch: {len(s41_df)} vs {BENCHMARK_N}"

    y_true_bm = s41_df["y_true"].values.astype(np.float64)
    y_s41_bm = s41_df["y_stage41"].values.astype(np.float64)
    y_s47_bm = s47_df["y_stage47"].values.astype(np.float64)
    cids_bm = s41_df["complex_id"].values

    npz_data = np.load(STAGE48_RESULTS_DIR / "stage48_contact_features.npz", allow_pickle=True)
    X_bm_A = npz_data["X_bm_A"]
    X_bm_raw = npz_data["X_bm_raw"]
    tot_bm = X_bm_raw[:, 4]

    # 3. Apply Frozen Pipeline
    fit_params = selected_pipe["fitted_pipeline_parameters"]
    coefs = np.array(fit_params["coefficients"], dtype=np.float64)
    intercept = float(fit_params["intercept"])
    mean_tot_train = float(fit_params["mean_total_contacts_train"])
    beta_calibrated = float(fit_params["beta_calibrated"])

    # Raw specialist prediction
    c_bm = X_bm_A @ coefs + intercept

    # Target-free structural amplitude weighting
    c_weight_bm = np.clip(tot_bm / (mean_tot_train + 1e-8), 0.5, 1.5)
    beta_x_bm = beta_calibrated * c_weight_bm

    # Final contact correction
    contact_correction_bm = beta_x_bm * c_bm

    # Final Stage 48 prediction
    y_stage48_bm = y_s41_bm + contact_correction_bm

    # 4. Compute Benchmark Metrics
    m48 = compute_metrics(y_true_bm, y_stage48_bm)
    m41 = compute_metrics(y_true_bm, y_s41_bm)
    m47 = compute_metrics(y_true_bm, y_s47_bm)

    delta_sse_48_41 = m48["sse"] - m41["sse"]
    delta_r2_48_41 = m48["r2"] - m41["r2"]
    delta_sse_48_47 = m48["sse"] - m47["sse"]
    delta_r2_48_47 = m48["r2"] - m47["r2"]

    print("\n" + "=" * 80)
    print(f"STAGE 48 FROZEN BENCHMARK RESULTS (N={BENCHMARK_N}, SST={BENCHMARK_SST})")
    print("=" * 80)
    print(f"  Stage 48 Capital R2: {m48['r2']:.6f}")
    print(f"  Stage 48 SSE:        {m48['sse']:.4f}")
    print(f"  Stage 48 MAE:        {m48['mae']:.4f}")
    print(f"  Stage 48 RMSE:       {m48['rmse']:.4f}")
    print(f"  Stage 48 Pearson r:  {m48['pearson_r']:.4f}")
    print("-" * 80)
    print(f"  Deltas vs Stage 41 (Validated Champion):")
    print(f"    Delta R2:  {delta_r2_48_41:+.6f}")
    print(f"    Delta SSE: {delta_sse_48_41:+.4f}")
    print(f"  Deltas vs Stage 47 (Provisional Champion R2={TARGET_R2:.6f}, SSE={TARGET_SSE:.4f}):")
    print(f"    Delta R2:  {delta_r2_48_47:+.6f}")
    print(f"    Delta SSE: {delta_sse_48_47:+.4f}")
    print("-" * 80)

    # 5. Success Check
    beats_stage47_numerical = (m48["r2"] > TARGET_R2) and (m48["sse"] < TARGET_SSE)
    beats_stage41 = (m48["r2"] > m41["r2"]) and (m48["sse"] < m41["sse"])
    print(f"  Beats Stage 41 (Baseline):              {beats_stage41}")
    print(f"  Beats Stage 47 (Provisional Champion):  {beats_stage47_numerical}")

    # 6. Save Predictions Table
    df_bm_out = pd.DataFrame({
        "mutation_id": s41_df["mutation_id"].values if "mutation_id" in s41_df else np.arange(BENCHMARK_N),
        "complex_id": cids_bm,
        "y_true": y_true_bm,
        "y_stage41": y_s41_bm,
        "y_stage47": y_s47_bm,
        "contact_correction": contact_correction_bm,
        "y_stage48": y_stage48_bm,
        "residual_stage48": y_true_bm - y_stage48_bm
    })
    out_preds_csv = STAGE48_RESULTS_DIR / "STAGE48_PREDICTIONS.csv"
    df_bm_out.to_csv(out_preds_csv, index=False)
    print(f"\n[OK] Predictions saved to: {out_preds_csv}")

    # 7. Save Benchmark Metrics Summary
    benchmark_metrics_summary = {
        "stage": 48,
        "n_samples": BENCHMARK_N,
        "n_complexes": BENCHMARK_N_COMPLEXES,
        "benchmark_sst": BENCHMARK_SST,
        "metrics_stage48": m48,
        "metrics_stage41": m41,
        "metrics_stage47": m47,
        "deltas_vs_stage41": {
            "delta_r2": delta_r2_48_41,
            "delta_sse": delta_sse_48_41,
            "delta_mae": m48["mae"] - m41["mae"],
            "delta_rmse": m48["rmse"] - m41["rmse"],
            "delta_pearson_r": m48["pearson_r"] - m41["pearson_r"]
        },
        "deltas_vs_stage47": {
            "delta_r2": delta_r2_48_47,
            "delta_sse": delta_sse_48_47,
            "delta_mae": m48["mae"] - m47["mae"],
            "delta_rmse": m48["rmse"] - m47["rmse"],
            "delta_pearson_r": m48["pearson_r"] - m47["pearson_r"]
        },
        "success_status": {
            "beats_stage41": beats_stage41,
            "beats_stage47": beats_stage47_numerical
        }
    }
    out_metrics_json = STAGE48_RESULTS_DIR / "stage48_benchmark_metrics.json"
    with open(out_metrics_json, "w") as f:
        json.dump(benchmark_metrics_summary, f, indent=2)

    print(f"[OK] Benchmark Metrics saved to: {out_metrics_json}")
    print("=" * 80)

if __name__ == "__main__":
    run_final_benchmark()
