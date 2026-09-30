"""
Stage 28 - Step 11: Run Paired Bootstrap & Permutation Tests
============================================================
Per Section 52 of Stage 28 Mission:
  - 2,000 paired bootstrap replicates (mean, median, 95% CI of ΔR² and ΔSSE)
  - 10,000 paired sign-flip permutation tests (two-sided p-value)
Outputs:
  results/stage28/stage28_bootstrap.json
  results/stage28/stage28_permutation.json
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage28.statistical_testing import run_paired_bootstrap, run_permutation_sign_flip_test

def run_statistical_tests():
    print("=" * 80)
    print("STAGE 28 - STEP 11: RUN PAIRED BOOTSTRAP & PERMUTATION TESTS")
    print("=" * 80)

    # 1. Load predictions
    pred_data = np.load("data/stage28/stage28_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage26 = pred_data['y_stage26']
    y_cand_raw = pred_data['y_cand_raw']

    # 2. Run 2,000 paired bootstrap resamples
    print("Running 2,000 paired bootstrap resamples...")
    boot_results = run_paired_bootstrap(y_true, y_cand_raw, y_stage26, n_boot=2000, seed=42)

    print(f"\nBootstrap Results (N=2,000):")
    print(f"  Observed ΔR²      : {boot_results['observed_delta_r2']:+.8f}")
    print(f"  Mean ΔR²          : {boot_results['mean_delta_r2']:+.8f}")
    print(f"  Median ΔR²        : {boot_results['median_delta_r2']:+.8f}")
    print(f"  95% CI ΔR²        : [{boot_results['ci95_delta_r2'][0]:+.8f}, {boot_results['ci95_delta_r2'][1]:+.8f}]")
    print(f"  Observed ΔSSE     : {boot_results['observed_delta_sse']:+.6f}")
    print(f"  Improved Fraction : {boot_results['improved_fraction'] * 100:.2f}%")
    print(f"  Bootstrap p-value : {boot_results['p_value_two_sided']:.4f}")

    # 3. Run 10,000 paired sign-flip permutation tests
    print("\nRunning 10,000 paired sign-flip permutation tests...")
    perm_results = run_permutation_sign_flip_test(y_true, y_cand_raw, y_stage26, n_perm=10000, seed=42)

    print(f"\nPermutation Test Results (N=10,000):")
    print(f"  Observed ΔSSE Stat: {perm_results['observed_stat_delta_sse']:+.6f}")
    print(f"  Null Mean         : {perm_results['mean_perm_stat']:+.8f}")
    print(f"  Null Std          : {perm_results['std_perm_stat']:.8f}")
    print(f"  Permutation p-val : {perm_results['permutation_p_value']:.4f}")

    # 4. Save results
    os.makedirs("results/stage28", exist_ok=True)
    out_boot = "results/stage28/stage28_bootstrap.json"
    with open(out_boot, "w") as f:
        json.dump(boot_results, f, indent=2)

    out_perm = "results/stage28/stage28_permutation.json"
    with open(out_perm, "w") as f:
        json.dump(perm_results, f, indent=2)

    print(f"\nSaved bootstrap results to {out_boot}")
    print(f"Saved permutation results to {out_perm}")
    print("Step 11 complete.")
    print("=" * 80)

if __name__ == '__main__':
    run_statistical_tests()
