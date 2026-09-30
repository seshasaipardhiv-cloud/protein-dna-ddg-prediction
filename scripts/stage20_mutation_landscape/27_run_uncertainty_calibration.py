"""
Stage 20 - Step 27: Run Uncertainty Calibration Diagnostics
===========================================================
Performs empirical uncertainty calibration checks:
  - Bins predictions by uncertainty sigma into 5 quantiles
  - Evaluates empirical RMSE per uncertainty bin
  - Calculates correlation between sigma and absolute prediction error
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 27: RUN UNCERTAINTY CALIBRATION DIAGNOSTICS")
    print("=" * 80)

    # 1. Load predictions
    df_preds = pd.read_csv("results/stage20/STAGE20_PREDICTIONS.csv")
    y_true = df_preds['y_true'].values
    y_pred = df_preds['y_pred_final'].values
    sigma = df_preds['uncertainty'].values
    abs_err = np.abs(y_true - y_pred)

    # 2. Correlation between sigma and absolute error
    r_sig_err = float(np.corrcoef(sigma, abs_err)[0, 1]) if np.std(sigma) > 1e-6 else 0.0
    print(f"Correlation r(sigma, |error|): {r_sig_err:.4f}")

    # 3. 5-bin calibration analysis
    n_bins = 5
    quantiles = np.linspace(0, 1, n_bins + 1)
    bin_edges = np.quantile(sigma, quantiles)

    bin_records = []
    print(f"\n{'Bin':<5} | {'Sigma Range':<20} | {'Count':<6} | {'Mean Sigma':<12} | {'Empirical RMSE':<14}")
    print("-" * 65)

    for i in range(n_bins):
        low, high = bin_edges[i], bin_edges[i + 1]
        mask = (sigma >= low) & (sigma <= high) if i == n_bins - 1 else (sigma >= low) & (sigma < high)
        n_b = int(np.sum(mask))
        if n_b == 0:
            continue
        mean_sig = float(np.mean(sigma[mask]))
        rmse_b = float(np.sqrt(np.mean((y_true[mask] - y_pred[mask]) ** 2)))

        bin_records.append({
            'bin_index': i + 1,
            'sigma_min': float(low),
            'sigma_max': float(high),
            'count': n_b,
            'mean_sigma': mean_sig,
            'empirical_rmse': rmse_b
        })

        print(f"{i+1:<5} | [{low:.3f}, {high:.3f}]       | {n_b:<6} | {mean_sig:12.4f} | {rmse_b:14.4f}")

    df_bins = pd.DataFrame(bin_records)
    df_bins.to_csv("results/stage20/stage20_uncertainty.csv", index=False)

    summary = {
        "corr_sigma_error": r_sig_err,
        "calibration_bins": bin_records
    }
    with open("results/stage20/stage20_uncertainty_calibration.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Uncertainty calibration diagnostics completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
