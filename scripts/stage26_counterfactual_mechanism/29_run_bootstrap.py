"""
Stage 26 - Step 29: Run 2,000 Paired Bootstrap Replicates
=========================================================
Runs 2,000 paired bootstrap resamples comparing raw Stage 26 candidate vs Stage 25 champion:
  - Mean, median, std of Delta R² and Delta SSE
  - 95% Confidence Intervals
  - Fraction improved vs worsened
  - Empirical two-sided p-value
Outputs results/stage26/stage26_bootstrap.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.statistical_testing import run_paired_bootstrap

def execute_bootstrap():
    print("=" * 80)
    print("STAGE 26 - STEP 29: RUN 2,000 PAIRED BOOTSTRAP REPLICATES")
    print("=" * 80)

    pred_data = np.load("data/stage26/stage26_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']

    boot_results = run_paired_bootstrap(
        y_true, y_cand_raw, y_stage25, n_boot=2000, seed=42, sst=1444.0118
    )

    print("Bootstrap Evaluation (2,000 replicates):")
    print(f"  Observed Delta R² : {boot_results['observed_delta_r2']:+.6f}")
    print(f"  Mean Delta R²     : {boot_results['mean_delta_r2']:+.6f}")
    print(f"  Median Delta R²   : {boot_results['median_delta_r2']:+.6f}")
    print(f"  95% CI Delta R²   : [{boot_results['ci95_delta_r2'][0]:+.6f}, {boot_results['ci95_delta_r2'][1]:+.6f}]")
    print(f"  Mean Delta SSE    : {boot_results['mean_delta_sse']:+.4f}")
    print(f"  Improved Fraction : {boot_results['improved_fraction'] * 100:.2f}%")
    print(f"  Worsened Fraction : {boot_results['worsened_fraction'] * 100:.2f}%")
    print(f"  Two-sided p-value : {boot_results['p_value_two_sided']:.4f}")

    out_file = "results/stage26/stage26_bootstrap.json"
    with open(out_file, "w") as f:
        json.dump(boot_results, f, indent=2)

    print(f"Saved bootstrap analysis to {out_file}")
    print("Step 29 complete.")
    print("=" * 80)

if __name__ == '__main__':
    execute_bootstrap()
