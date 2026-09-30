"""
Stage 22 - Step 19: Run Paired Bootstrap Analysis (2,000 Replicates)
===================================================================
Executes 2,000 paired bootstrap resamples comparing raw Stage 22 candidate
versus Stage 21 working champion (alpha = 0.15).
Computes 95% CI of ΔR² and ΔSSE, empirical p-value, improved/worsened fractions.
Saves results/stage22/stage22_bootstrap.json and results/stage22/stage22_bootstrap.csv.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.statistical_testing import run_paired_bootstrap

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 19: RUN PAIRED BOOTSTRAP ANALYSIS (2,000 REPLICATES)")
    print("=" * 80)

    data = np.load("data/stage22/stage22_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    print(f"Running 2,000 paired bootstrap resamples on N={len(y_true)} mutations...")
    boot_res = run_paired_bootstrap(y_true, y_cand, y_s21_champ, n_boot=2000, seed=42)

    print("\nPaired Bootstrap Results vs Stage 21 Champion (2,000 Replicates):")
    print(f"  Mean ΔR²          : {boot_res['mean_delta_r2']:+.6f}")
    print(f"  Median ΔR²        : {boot_res['median_delta_r2']:+.6f}")
    print(f"  95% CI ΔR²        : [{boot_res['ci_delta_r2_95'][0]:+.6f}, {boot_res['ci_delta_r2_95'][1]:+.6f}]")
    print(f"  Mean ΔSSE         : {boot_res['mean_delta_sse']:+.4f}")
    print(f"  95% CI ΔSSE       : [{boot_res['ci_delta_sse_95'][0]:+.4f}, {boot_res['ci_delta_sse_95'][1]:+.4f}]")
    print(f"  Fraction Improved : {boot_res['fraction_improved']*100:.2f}%")
    print(f"  Fraction Worsened : {boot_res['fraction_worsened']*100:.2f}%")
    print(f"  Empirical p-value : {boot_res['p_value']:.4f}")

    with open("results/stage22/stage22_bootstrap.json", "w") as fp:
        json.dump(boot_res, fp, indent=2)

    df_boot = pd.DataFrame([{
        "n_boot": boot_res["n_boot"],
        "mean_delta_r2": boot_res["mean_delta_r2"],
        "ci_r2_lower": boot_res["ci_delta_r2_95"][0],
        "ci_r2_upper": boot_res["ci_delta_r2_95"][1],
        "mean_delta_sse": boot_res["mean_delta_sse"],
        "ci_sse_lower": boot_res["ci_delta_sse_95"][0],
        "ci_sse_upper": boot_res["ci_delta_sse_95"][1],
        "fraction_improved": boot_res["fraction_improved"],
        "p_value": boot_res["p_value"]
    }])
    df_boot.to_csv("results/stage22/stage22_bootstrap.csv", index=False)

    print("Paired bootstrap analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
