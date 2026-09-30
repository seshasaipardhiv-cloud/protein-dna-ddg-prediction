"""
Stage 27 - Step 12: Run Paired Bootstrap & Permutation Tests
===========================================================
Runs rigorous statistical hypothesis testing:
  1. 2,000 paired bootstrap replicates (mean, median, 95% CI of Delta R² and Delta SSE)
  2. 10,000 paired permutation / sign-flip tests
Outputs results/stage27/stage27_bootstrap.json and results/stage27/stage27_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage27.statistical_testing import run_paired_bootstrap, run_permutation_test

def execute_statistical_tests():
    print("=" * 80)
    print("STAGE 27 - STEP 12: RUN PAIRED BOOTSTRAP & PERMUTATION TESTS")
    print("=" * 80)

    pred_data = np.load("data/stage27/stage27_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']
    sst = 1444.0118

    # 1. Bootstrap
    print("Running 2,000 paired bootstrap resamples...")
    boot_results = run_paired_bootstrap(y_true, y_cand_raw, y_stage26, n_boot=2000, seed=42, sst=sst)
    print(f"  Observed Delta R² : {boot_results['observed_delta_r2']:+.6f}")
    print(f"  Mean Delta R²     : {boot_results['mean_delta_r2']:+.6f} (95% CI: [{boot_results['ci95_delta_r2'][0]:+.6f}, {boot_results['ci95_delta_r2'][1]:+.6f}])")
    print(f"  Observed Delta SSE: {boot_results['observed_delta_sse']:+.4f}")
    print(f"  Improved Fraction : {boot_results['improved_fraction'] * 100:.1f}%")
    print(f"  Two-sided p-value : {boot_results['p_value_two_sided']:.4f}")

    os.makedirs("results/stage27", exist_ok=True)
    with open("results/stage27/stage27_bootstrap.json", "w") as f:
        json.dump(boot_results, f, indent=2)

    # 2. Permutation test
    print("\nRunning 10,000 paired permutation sign-flip tests...")
    perm_results = run_permutation_test(y_true, y_cand_raw, y_stage26, n_perm=10000, seed=42)
    print(f"  Observed Statistic: {perm_results['observed_stat_delta_sse']:+.4f}")
    print(f"  Permutation p-val : {perm_results['permutation_p_str']}")

    with open("results/stage27/stage27_permutation.json", "w") as f:
        json.dump(perm_results, f, indent=2)

    print("\nStep 12 complete.")
    print("=" * 80)

if __name__ == '__main__':
    execute_statistical_tests()
