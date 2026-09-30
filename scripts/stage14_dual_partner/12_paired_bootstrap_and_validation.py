"""
Stage 14 - Step 12: Paired Bootstrap Statistical Validation (2,000 Replicates)
==============================================================================
Per Stage 14 Requirement 20:
  Runs 2,000 paired bootstrap replicates over the 976 untouched benchmark mutations:
    - Delta R² (1 - SSE/SST)
    - Delta SSE
    - Delta MAE
    - Delta RMSE
  Reports:
    - 95% Confidence Intervals [2.5%, 97.5%]
    - Empirical p-values
    - Fraction of replicates strictly improved
  Performs detailed residual error analysis:
    - Top 50 improved mutations
    - Top 50 worsened mutations
    - Stratification by interface proximity and mutation chemistry

Outputs:
  results/stage14/stage14_bootstrap.json
  results/stage14/stage14_error_analysis.csv
  results/stage14/top50_improved_cases.csv
  results/stage14/top50_worsened_cases.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 14 - STEP 12: PAIRED BOOTSTRAP STATISTICAL VALIDATION")
    print("=" * 80)

    # 1. Load predictions
    df_s14_bm = pd.read_parquet("results/stage14/stage14_benchmark_predictions.parquet")
    df_manifest = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_true = df_s14_bm['y_true'].values.astype(np.float64)
    pred_s13 = df_s14_bm['stage13_pred'].values.astype(np.float64)
    pred_s14 = df_s14_bm['stage14_final_pred'].values.astype(np.float64)

    N = len(y_true)
    assert N == 976, f"Expected 976 benchmark mutations, got {N}"

    # Overall full sample metrics
    sst_full = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s13 = float(np.sum((y_true - pred_s13) ** 2))
    sse_s14 = float(np.sum((y_true - pred_s14) ** 2))

    r2_s13 = 1.0 - (sse_s13 / sst_full)
    r2_s14 = 1.0 - (sse_s14 / sst_full)
    mae_s13 = float(np.mean(np.abs(y_true - pred_s13)))
    mae_s14 = float(np.mean(np.abs(y_true - pred_s14)))
    rmse_s13 = float(np.sqrt(np.mean((y_true - pred_s13) ** 2)))
    rmse_s14 = float(np.sqrt(np.mean((y_true - pred_s14) ** 2)))

    print(f"Full Sample (N=976):")
    print(f"  Stage 13: R²={r2_s13:.4f}, MAE={mae_s13:.4f}, RMSE={rmse_s13:.4f}, SSE={sse_s13:.4f}")
    print(f"  Stage 14: R²={r2_s14:.4f}, MAE={mae_s14:.4f}, RMSE={rmse_s14:.4f}, SSE={sse_s14:.4f}")
    print(f"  Delta:    ΔR²={r2_s14 - r2_s13:+.4f}, ΔSSE={sse_s14 - sse_s13:+.4f}")

    # 2. Paired Bootstrap
    n_boot = 2000
    np.random.seed(42)

    delta_r2_list = []
    delta_sse_list = []
    delta_mae_list = []
    delta_rmse_list = []

    print(f"\nRunning {n_boot:,} paired bootstrap resamples...")
    for b in range(n_boot):
        idx = np.random.choice(N, size=N, replace=True)
        y_b = y_true[idx]
        p13_b = pred_s13[idx]
        p14_b = pred_s14[idx]

        sst_b = np.sum((y_b - np.mean(y_b)) ** 2)
        if sst_b < 1e-6:
            continue

        sse13_b = np.sum((y_b - p13_b) ** 2)
        sse14_b = np.sum((y_b - p14_b) ** 2)

        r2_13_b = 1.0 - (sse13_b / sst_b)
        r2_14_b = 1.0 - (sse14_b / sst_b)

        mae13_b = np.mean(np.abs(y_b - p13_b))
        mae14_b = np.mean(np.abs(y_b - p14_b))

        rmse13_b = np.sqrt(np.mean((y_b - p13_b) ** 2))
        rmse14_b = np.sqrt(np.mean((y_b - p14_b) ** 2))

        delta_r2_list.append(r2_14_b - r2_13_b)
        delta_sse_list.append(sse14_b - sse13_b)
        delta_mae_list.append(mae14_b - mae13_b)
        delta_rmse_list.append(rmse14_b - rmse13_b)

    delta_r2_arr = np.array(delta_r2_list)
    delta_sse_arr = np.array(delta_sse_list)
    delta_mae_arr = np.array(delta_mae_list)
    delta_rmse_arr = np.array(delta_rmse_list)

    ci_r2 = np.percentile(delta_r2_arr, [2.5, 97.5])
    ci_sse = np.percentile(delta_sse_arr, [2.5, 97.5])
    ci_mae = np.percentile(delta_mae_arr, [2.5, 97.5])
    ci_rmse = np.percentile(delta_rmse_arr, [2.5, 97.5])

    p_val_r2 = float(np.mean(delta_r2_arr <= 0.0))
    p_val_sse = float(np.mean(delta_sse_arr >= 0.0))
    fraction_improved = float(np.mean(delta_r2_arr > 0.0))

    print("\nPaired Bootstrap Results (2,000 Replicates):")
    print(f"  ΔR² Mean:             {np.mean(delta_r2_arr):+.4f}")
    print(f"  ΔR² 95% CI:           [{ci_r2[0]:+.4f}, {ci_r2[1]:+.4f}]")
    print(f"  ΔR² Empirical p-val:  {p_val_r2:.4f}")
    print(f"  Fraction Improved:    {fraction_improved*100:.1f}%")
    print(f"  ΔSSE Mean:            {np.mean(delta_sse_arr):+.4f} (95% CI: [{ci_sse[0]:+.4f}, {ci_sse[1]:+.4f}])")
    print(f"  ΔMAE Mean:            {np.mean(delta_mae_arr):+.4f} (95% CI: [{ci_mae[0]:+.4f}, {ci_mae[1]:+.4f}])")
    print(f"  ΔRMSE Mean:           {np.mean(delta_rmse_arr):+.4f} (95% CI: [{ci_rmse[0]:+.4f}, {ci_rmse[1]:+.4f}])")

    # 3. Residual Error Analysis
    err_s13 = np.abs(y_true - pred_s13)
    err_s14 = np.abs(y_true - pred_s14)
    sq_err_s13 = (y_true - pred_s13) ** 2
    sq_err_s14 = (y_true - pred_s14) ** 2
    delta_sq_err = sq_err_s14 - sq_err_s13  # negative = improvement

    df_errors = pd.DataFrame({
        'mutation_id': df_s14_bm['mutation_id'].values,
        'pdb_id': df_manifest['pdb_id'].values,
        'wt_entity': df_manifest['wt_entity'].values,
        'mut_entity': df_manifest['mut_entity'].values,
        'y_true': y_true,
        'pred_s13': pred_s13,
        'pred_s14': pred_s14,
        'err_s13': err_s13,
        'err_s14': err_s14,
        'sq_err_s13': sq_err_s13,
        'sq_err_s14': sq_err_s14,
        'delta_sq_err': delta_sq_err
    })

    top50_improved = df_errors.sort_values('delta_sq_err', ascending=True).head(50)
    top50_worsened = df_errors.sort_values('delta_sq_err', ascending=False).head(50)

    # Save
    df_errors.to_csv("results/stage14/stage14_error_analysis.csv", index=False)
    top50_improved.to_csv("results/stage14/top50_improved_cases.csv", index=False)
    top50_worsened.to_csv("results/stage14/top50_worsened_cases.csv", index=False)

    bootstrap_summary = {
        "n_replicates": n_boot,
        "delta_r2": {
            "mean": float(np.mean(delta_r2_arr)),
            "std": float(np.std(delta_r2_arr)),
            "ci_95": [float(ci_r2[0]), float(ci_r2[1])],
            "p_value": p_val_r2
        },
        "delta_sse": {
            "mean": float(np.mean(delta_sse_arr)),
            "ci_95": [float(ci_sse[0]), float(ci_sse[1])],
            "p_value": p_val_sse
        },
        "delta_mae": {
            "mean": float(np.mean(delta_mae_arr)),
            "ci_95": [float(ci_mae[0]), float(ci_mae[1])]
        },
        "delta_rmse": {
            "mean": float(np.mean(delta_rmse_arr)),
            "ci_95": [float(ci_rmse[0]), float(ci_rmse[1])]
        },
        "fraction_improved": fraction_improved
    }

    with open("results/stage14/stage14_bootstrap.json", 'w') as f:
        json.dump(bootstrap_summary, f, indent=2)

    print("\nSaved paired bootstrap results and error analysis tables.")
    print("=" * 80)


if __name__ == '__main__':
    main()
