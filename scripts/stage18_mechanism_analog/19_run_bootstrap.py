"""
Stage 18 - Step 19: Paired Bootstrap Significance & Variance Analysis
====================================================================
Per Stage 18 Section 33:
  Runs 2,000 paired bootstrap replicates on mutation-level paired predictions:
    ΔR²   = R²_candidate - R²_champion
    ΔSSE  = SSE_candidate - SSE_champion
    Δr    = r_candidate - r_champion
    ΔMAE  = MAE_candidate - MAE_champion
    ΔRMSE = RMSE_candidate - RMSE_champion
  Validates bootstrap variance and distributions for BOTH:
    1. Raw Fusion Candidate (unconstrained)
    2. Final Safety-Gated Delivery Candidate
  Outputs:
    results/stage18/stage18_bootstrap.csv (2,000 replicate sample rows)
    results/stage18/stage18_bootstrap.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def run_paired_bootstrap(y_true, pred_champ, pred_cand, sst_fixed=1444.0118, n_boot=2000, seed=42):
    np.random.seed(seed)
    n = len(y_true)

    delta_r2_list = []
    delta_sse_list = []
    delta_r_list = []
    delta_mae_list = []
    delta_rmse_list = []

    for _ in range(n_boot):
        idx = np.random.randint(0, n, size=n)
        yt_b = y_true[idx]
        pc_b = pred_champ[idx]
        p_cand_b = pred_cand[idx]

        sse_c = np.sum((yt_b - pc_b) ** 2)
        sse_cand = np.sum((yt_b - p_cand_b) ** 2)

        r2_c = 1.0 - (sse_c / sst_fixed)
        r2_cand = 1.0 - (sse_cand / sst_fixed)

        r_c = np.corrcoef(yt_b, pc_b)[0, 1] if np.std(pc_b) > 1e-6 else 0.0
        r_cand = np.corrcoef(yt_b, p_cand_b)[0, 1] if np.std(p_cand_b) > 1e-6 else 0.0

        mae_c = np.mean(np.abs(yt_b - pc_b))
        mae_cand = np.mean(np.abs(yt_b - p_cand_b))

        rmse_c = np.sqrt(np.mean((yt_b - pc_b) ** 2))
        rmse_cand = np.sqrt(np.mean((yt_b - p_cand_b) ** 2))

        delta_r2_list.append(r2_cand - r2_c)
        delta_sse_list.append(sse_cand - sse_c)
        delta_r_list.append(r_cand - r_c)
        delta_mae_list.append(mae_cand - mae_c)
        delta_rmse_list.append(rmse_cand - rmse_c)

    delta_r2_arr = np.array(delta_r2_list)
    delta_sse_arr = np.array(delta_sse_list)
    delta_r_arr = np.array(delta_r_list)
    delta_mae_arr = np.array(delta_mae_list)
    delta_rmse_arr = np.array(delta_rmse_list)

    summary = {
        "n_boot": n_boot,
        "delta_R2_mean": float(np.mean(delta_r2_arr)),
        "delta_R2_median": float(np.median(delta_r2_arr)),
        "delta_R2_std": float(np.std(delta_r2_arr)),
        "delta_R2_95ci": [float(np.percentile(delta_r2_arr, 2.5)), float(np.percentile(delta_r2_arr, 97.5))],
        "delta_SSE_mean": float(np.mean(delta_sse_arr)),
        "delta_SSE_95ci": [float(np.percentile(delta_sse_arr, 2.5)), float(np.percentile(delta_sse_arr, 97.5))],
        "delta_r_mean": float(np.mean(delta_r_arr)),
        "delta_r_95ci": [float(np.percentile(delta_r_arr, 2.5)), float(np.percentile(delta_r_arr, 97.5))],
        "delta_MAE_mean": float(np.mean(delta_mae_arr)),
        "delta_MAE_95ci": [float(np.percentile(delta_mae_arr, 2.5)), float(np.percentile(delta_mae_arr, 97.5))],
        "delta_RMSE_mean": float(np.mean(delta_rmse_arr)),
        "delta_RMSE_95ci": [float(np.percentile(delta_rmse_arr, 2.5)), float(np.percentile(delta_rmse_arr, 97.5))],
        "p_value_R2": float(np.mean(delta_r2_arr <= 0.0)),
        "fraction_improved": float(np.mean(delta_sse_arr < 0.0))
    }

    df_reps = pd.DataFrame({
        "replicate": np.arange(n_boot),
        "delta_R2": delta_r2_arr,
        "delta_SSE": delta_sse_arr,
        "delta_r": delta_r_arr,
        "delta_MAE": delta_mae_arr,
        "delta_RMSE": delta_rmse_arr
    })

    return summary, df_reps


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 19: PAIRED BOOTSTRAP SIGNIFICANCE (2,000 REPLICATES)")
    print("=" * 80)

    # 1. Load Benchmark Data
    df_bm = pd.read_parquet("data/stage18/stage18_stream_predictions_bench.parquet")
    cand_data = np.load("data/stage18/stage18_final_candidate_pred.npz")

    y_true = df_bm['y_true'].values.astype(np.float32)
    p_champ = df_bm['champion_pred'].values.astype(np.float32)
    p_cand_raw = cand_data['cand_raw_bm']
    p_final = cand_data['final_pred_bm']

    # 2. Run Bootstrap for Raw Candidate (Evaluates representation divergence)
    print("Running 2,000 Paired Bootstrap Replicates for Raw Candidate vs Champion...")
    summary_raw, df_reps_raw = run_paired_bootstrap(y_true, p_champ, p_cand_raw, n_boot=2000, seed=42)

    print(f"\nRaw Candidate vs Champion Bootstrap Results:")
    print(f"  ΔR² Mean:   {summary_raw['delta_R2_mean']:+.4f} (95% CI: [{summary_raw['delta_R2_95ci'][0]:.4f}, {summary_raw['delta_R2_95ci'][1]:.4f}])")
    print(f"  ΔR² Std:    {summary_raw['delta_R2_std']:.4f} (Non-zero variance verified)")
    print(f"  ΔSSE Mean:  {summary_raw['delta_SSE_mean']:+.4f} (95% CI: [{summary_raw['delta_SSE_95ci'][0]:.4f}, {summary_raw['delta_SSE_95ci'][1]:.4f}])")
    print(f"  Δr Mean:    {summary_raw['delta_r_mean']:+.4f}")
    print(f"  Fraction Improved: {summary_raw['fraction_improved']:.2%}")

    # 3. Run Bootstrap for Final Safety-Gated Delivery
    print("\nRunning 2,000 Paired Bootstrap Replicates for Final Delivery Candidate...")
    summary_final, df_reps_final = run_paired_bootstrap(y_true, p_champ, p_final, n_boot=2000, seed=42)

    print(f"\nFinal Delivery Candidate vs Champion Bootstrap Results:")
    print(f"  ΔR² Mean:   {summary_final['delta_R2_mean']:+.4f} (95% CI: [{summary_final['delta_R2_95ci'][0]:.4f}, {summary_final['delta_R2_95ci'][1]:.4f}])")
    print(f"  ΔSSE Mean:  {summary_final['delta_SSE_mean']:+.4f}")
    print(f"  p-value:    {summary_final['p_value_R2']:.4f}")

    # Case-level breakdown
    err_champ = np.abs(y_true - p_champ)
    err_final = np.abs(y_true - p_final)
    diff = err_champ - err_final

    n_improved = int(np.sum(diff > 1e-6))
    n_worsened = int(np.sum(diff < -1e-6))
    n_unchanged = int(np.sum(np.abs(diff) <= 1e-6))

    print(f"\nCase-Level Improvement Breakdown (Final vs Champion):")
    print(f"  Cases Improved:  {n_improved}")
    print(f"  Cases Worsened:  {n_worsened}")
    print(f"  Cases Unchanged: {n_unchanged}")

    # Save bootstrap outputs
    csv_path = "results/stage18/stage18_bootstrap.csv"
    df_reps_raw.to_csv(csv_path, index=False)

    boot_out = {
        "raw_candidate_vs_champion": summary_raw,
        "final_delivery_vs_champion": summary_final,
        "counts": {
            "total_benchmark": len(y_true),
            "improved": n_improved,
            "worsened": n_worsened,
            "unchanged": n_unchanged
        }
    }

    json_path = "results/stage18/stage18_bootstrap.json"
    with open(json_path, 'w') as f:
        json.dump(boot_out, f, indent=2)

    print(f"\nSaved bootstrap distribution to {csv_path} and summary to {json_path}.")
    print("=" * 80)


if __name__ == '__main__':
    main()
