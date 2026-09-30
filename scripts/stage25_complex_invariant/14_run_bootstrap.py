"""
Stage 25 - Step 14: Paired Bootstrap Statistical Testing (2,000 resamples)
========================================================================
Runs 2,000 paired bootstrap iterations on raw Stage 25 predictions vs Stage 21 champion.
Reports 95% CI for delta R² and delta SSE, improved fraction, and p-value.
Saves to results/stage25/stage25_bootstrap.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.statistical_testing import run_paired_bootstrap

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 14: PAIRED BOOTSTRAP VALIDATION (2,000 RESAMPLES)")
    print("=" * 80)

    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    print("Running 2,000 paired bootstrap resamples (raw candidate vs Stage 21 champion)...")
    boot_res = run_paired_bootstrap(
        y_true,
        y_cand_raw,
        y_s21_champ,
        n_boot=2000,
        seed=42,
        sst=1444.0118
    )

    print(f"  Observed delta R²  : {boot_res['observed_delta_r2']:+.6f}")
    print(f"  Mean delta R²      : {boot_res['mean_delta_r2']:+.6f}")
    print(f"  Median delta R²    : {boot_res['median_delta_r2']:+.6f}")
    print(f"  95% CI delta R²    : [{boot_res['ci95_delta_r2'][0]:+.6f}, {boot_res['ci95_delta_r2'][1]:+.6f}]")
    print(f"  Mean delta SSE     : {boot_res['mean_delta_sse']:+.4f}")
    print(f"  95% CI delta SSE   : [{boot_res['ci95_delta_sse'][0]:+.4f}, {boot_res['ci95_delta_sse'][1]:+.4f}]")
    print(f"  Improved fraction  : {boot_res['improved_fraction']*100:.2f}%")
    print(f"  Worsened fraction  : {boot_res['worsened_fraction']*100:.2f}%")
    print(f"  Bootstrap p-value  : {boot_res['p_value_two_sided']:.4f}")

    with open("results/stage25/stage25_bootstrap.json", "w") as fp:
        json.dump(boot_res, fp, indent=2)

    print("\nBootstrap testing completed and saved to results/stage25/stage25_bootstrap.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
