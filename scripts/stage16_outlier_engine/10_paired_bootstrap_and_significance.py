"""
Stage 16 - Step 10: Paired Bootstrap Significance & Uncertainty Analysis
========================================================================
Per Stage 16 Requirement 23:
  1. Computes 2,000 paired bootstrap replicates comparing Stage 16 Delivery vs
     Stage 15 Champion, and Stage 16 Filtered Candidate vs Stage 15 Champion.
  2. Computes 95% confidence intervals for R², r, MAE, and RMSE.
  3. Evaluates paired SSE difference, MAE difference, and RMSE difference.

Outputs:
  results/stage16/stage16_bootstrap.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def run_paired_bootstrap(y_true, pred_cand, pred_champ, n_boot=2000, seed=42):
    """Computes paired bootstrap distribution of delta R2, delta r, delta MAE, delta RMSE."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    sst_fixed = 1444.0118

    delta_r2_list = []
    delta_r_list = []
    delta_mae_list = []
    delta_rmse_list = []
    delta_sse_list = []
    r2_cand_list = []
    r_cand_list = []

    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True)
        yt = y_true[idx]
        pcand = pred_cand[idx]
        pchamp = pred_champ[idx]

        sse_cand = np.sum((yt - pcand) ** 2)
        sse_champ = np.sum((yt - pchamp) ** 2)

        r2_cand = 1.0 - (sse_cand / sst_fixed)
        r2_champ = 1.0 - (sse_champ / sst_fixed)
        delta_r2 = r2_cand - r2_champ

        r_cand = stats.pearsonr(yt, pcand)[0]
        r_champ = stats.pearsonr(yt, pchamp)[0]
        delta_r = r_cand - r_champ

        mae_cand = np.mean(np.abs(yt - pcand))
        mae_champ = np.mean(np.abs(yt - pchamp))
        delta_mae = mae_cand - mae_champ

        rmse_cand = np.sqrt(np.mean((yt - pcand) ** 2))
        rmse_champ = np.sqrt(np.mean((yt - pchamp) ** 2))
        delta_rmse = rmse_cand - rmse_champ

        delta_r2_list.append(delta_r2)
        delta_r_list.append(delta_r)
        delta_mae_list.append(delta_mae)
        delta_rmse_list.append(delta_rmse)
        delta_sse_list.append(sse_cand - sse_champ)
        r2_cand_list.append(r2_cand)
        r_cand_list.append(r_cand)

    delta_r2_arr = np.array(delta_r2_list)
    delta_r_arr = np.array(delta_r_list)
    delta_mae_arr = np.array(delta_mae_list)
    delta_rmse_arr = np.array(delta_rmse_list)
    delta_sse_arr = np.array(delta_sse_list)

    p_val_r2 = float(np.mean(delta_r2_arr <= 0.0))

    return {
        "n_boot": n_boot,
        "delta_R2_mean": float(np.mean(delta_r2_arr)),
        "delta_R2_std": float(np.std(delta_r2_arr)),
        "delta_R2_95ci": [float(np.percentile(delta_r2_arr, 2.5)), float(np.percentile(delta_r2_arr, 97.5))],
        "p_value_R2": p_val_r2,
        "delta_r_mean": float(np.mean(delta_r_arr)),
        "delta_r_std": float(np.std(delta_r_arr)),
        "delta_r_95ci": [float(np.percentile(delta_r_arr, 2.5)), float(np.percentile(delta_r_arr, 97.5))],
        "delta_MAE_mean": float(np.mean(delta_mae_arr)),
        "delta_MAE_95ci": [float(np.percentile(delta_mae_arr, 2.5)), float(np.percentile(delta_mae_arr, 97.5))],
        "delta_RMSE_mean": float(np.mean(delta_rmse_arr)),
        "delta_RMSE_95ci": [float(np.percentile(delta_rmse_arr, 2.5)), float(np.percentile(delta_rmse_arr, 97.5))],
        "delta_SSE_mean": float(np.mean(delta_sse_arr)),
        "candidate_R2_95ci": [float(np.percentile(r2_cand_list, 2.5)), float(np.percentile(r2_cand_list, 97.5))],
        "candidate_r_95ci": [float(np.percentile(r_cand_list, 2.5)), float(np.percentile(r_cand_list, 97.5))]
    }


def main():
    print("=" * 80)
    print("STAGE 16 - STEP 10: PAIRED BOOTSTRAP SIGNIFICANCE & UNCERTAINTY ANALYSIS")
    print("=" * 80)

    # 1. Load predictions
    df_bm = pd.read_parquet("results/stage16/stage16_benchmark_predictions.parquet")
    df_preds = pd.read_parquet("results/stage16/stage16_transfer_predictions.parquet")

    y_bm = df_bm['y_true'].values
    pred_delivery = df_bm['stage16_final_pred'].values
    pred_champ = df_bm['stage15_champion_pred'].values
    pred_cand_d = df_preds['pred_model_d_gbdt'].values
    pred_cand_b = df_preds['pred_model_b_gbdt'].values

    # 2. Run bootstrap comparisons
    print("Running 2,000 paired bootstrap replicates for Stage 16 Delivery vs Stage 15 Champion...")
    boot_delivery_vs_champ = run_paired_bootstrap(y_bm, pred_delivery, pred_champ, n_boot=2000)

    print("Running 2,000 paired bootstrap replicates for High-Confidence Filtered Candidate vs Champion...")
    boot_cand_d_vs_champ = run_paired_bootstrap(y_bm, pred_cand_d, pred_champ, n_boot=2000)

    print("Running 2,000 paired bootstrap replicates for Robust-Filtered Candidate vs Champion...")
    boot_cand_b_vs_champ = run_paired_bootstrap(y_bm, pred_cand_b, pred_champ, n_boot=2000)

    results = {
        "delivery_vs_champion": boot_delivery_vs_champ,
        "high_confidence_candidate_vs_champion": boot_cand_d_vs_champ,
        "filtered_candidate_vs_champion": boot_cand_b_vs_champ
    }

    out_path = "results/stage16/stage16_bootstrap.json"
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nBootstrap Results (Final Delivery vs Stage 15 Champion):")
    print(f"  Delta R2 Mean: {boot_delivery_vs_champ['delta_R2_mean']:.6f} (95% CI: [{boot_delivery_vs_champ['delta_R2_95ci'][0]:.4f}, {boot_delivery_vs_champ['delta_R2_95ci'][1]:.4f}])")
    print(f"  Delta r  Mean: {boot_delivery_vs_champ['delta_r_mean']:.6f} (95% CI: [{boot_delivery_vs_champ['delta_r_95ci'][0]:.4f}, {boot_delivery_vs_champ['delta_r_95ci'][1]:.4f}])")
    print(f"  p-value (R2 improvement): {boot_delivery_vs_champ['p_value_R2']:.4f}")

    print(f"\nBootstrap Results (High-Confidence Filtered Candidate vs Champion):")
    print(f"  Delta R2 Mean: {boot_cand_d_vs_champ['delta_R2_mean']:.4f} (95% CI: [{boot_cand_d_vs_champ['delta_R2_95ci'][0]:.4f}, {boot_cand_d_vs_champ['delta_R2_95ci'][1]:.4f}])")
    print(f"  Delta r  Mean: {boot_cand_d_vs_champ['delta_r_mean']:.4f} (95% CI: [{boot_cand_d_vs_champ['delta_r_95ci'][0]:.4f}, {boot_cand_d_vs_champ['delta_r_95ci'][1]:.4f}])")
    print(f"  Delta SSE Mean: {boot_cand_d_vs_champ['delta_SSE_mean']:.2f}")

    print(f"\nSaved bootstrap results to: {out_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
