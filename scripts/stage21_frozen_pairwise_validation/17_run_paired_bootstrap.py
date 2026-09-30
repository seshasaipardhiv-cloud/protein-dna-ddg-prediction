"""
Stage 21 - Step 17: Run Paired Bootstrap Significance Analysis (2,000 Replicates)
================================================================================
Performs 2,000 paired bootstrap resamples on the raw candidate predictions
versus the operational champion baseline:
  - Resamples (y_true, y_cand, y_champ) with replacement (N=976)
  - Computes empirical distributions of ΔR² and ΔSSE
  - 95% Confidence Intervals for ΔR² and ΔSSE
  - Fractions of resamples improved, worsened, unchanged
  - Two-sided empirical p-value
Saves to results/stage21/stage21_bootstrap.json and results/stage21/stage21_bootstrap.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.statistical_testing import run_paired_bootstrap

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 17: RUN PAIRED BOOTSTRAP SIGNIFICANCE (2,000 REPLICATES)")
    print("=" * 80)

    # 1. Load predictions
    data = np.load("data/stage21/stage21_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_champ = data['y_champ']

    print(f"Executing 2,000 paired bootstrap resamples on N={len(y_true)} mutations...")
    boot_results = run_paired_bootstrap(y_true, y_cand, y_champ, n_boot=2000, seed=42)

    print("\nPaired Bootstrap Results (2,000 Replicates):")
    print(f"  Mean ΔR²          : {boot_results['mean_delta_r2']:+.4f}")
    print(f"  Median ΔR²        : {boot_results['median_delta_r2']:+.4f}")
    print(f"  Std ΔR²           : {boot_results['std_delta_r2']:.4f}")
    print(f"  95% CI ΔR²        : [{boot_results['ci_delta_r2_95'][0]:+.4f}, {boot_results['ci_delta_r2_95'][1]:+.4f}]")
    print(f"  Mean ΔSSE         : {boot_results['mean_delta_sse']:+.4f}")
    print(f"  Median ΔSSE       : {boot_results['median_delta_sse']:+.4f}")
    print(f"  95% CI ΔSSE       : [{boot_results['ci_delta_sse_95'][0]:+.4f}, {boot_results['ci_delta_sse_95'][1]:+.4f}]")
    print(f"  Fraction Improved : {boot_results['fraction_improved']*100:.2f}%")
    print(f"  Fraction Worsened : {boot_results['fraction_worsened']*100:.2f}%")
    print(f"  Empirical p-value : {boot_results['p_value']:.4f}")

    with open("results/stage21/stage21_bootstrap.json", "w") as fp:
        json.dump(boot_results, fp, indent=2)

    df_boot = pd.DataFrame([{
        "n_boot": boot_results["n_boot"],
        "mean_delta_r2": boot_results["mean_delta_r2"],
        "ci_r2_lower": boot_results["ci_delta_r2_95"][0],
        "ci_r2_upper": boot_results["ci_delta_r2_95"][1],
        "mean_delta_sse": boot_results["mean_delta_sse"],
        "ci_sse_lower": boot_results["ci_delta_sse_95"][0],
        "ci_sse_upper": boot_results["ci_delta_sse_95"][1],
        "fraction_improved": boot_results["fraction_improved"],
        "p_value": boot_results["p_value"]
    }])
    df_boot.to_csv("results/stage21/stage21_bootstrap.csv", index=False)

    print("Paired bootstrap analysis successfully completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
