"""
Stage 21 - Step 18: Run Paired Permutation Test (10,000 Permutations)
====================================================================
Performs 10,000 paired sign-flip permutations under H0 (null hypothesis:
  the candidate and the champion have exchangeable squared errors).
Computes exact two-sided permutation p-value:
  p = fraction of null deltas with |null_delta| >= |observed_delta_sse|
Saves to results/stage21/stage21_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage21.statistical_testing import run_permutation_test

def main():
    print("=" * 80)
    print("STAGE 21 - STEP 18: RUN PAIRED PERMUTATION TEST (10,000 PERMUTATIONS)")
    print("=" * 80)

    # 1. Load predictions
    data = np.load("data/stage21/stage21_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_champ = data['y_champ']

    print(f"Executing 10,000 paired permutations on N={len(y_true)} mutations...")
    perm_results = run_permutation_test(y_true, y_cand, y_champ, n_perm=10000, seed=42)

    print("\nPermutation Test Results (10,000 Permutations under H0):")
    print(f"  Observed ΔSSE      : {perm_results['observed_delta_sse']:+.4f}")
    print(f"  Null Mean ΔSSE     : {perm_results['null_mean']:+.4f}")
    print(f"  Null Std ΔSSE      : {perm_results['null_sd']:.4f}")
    print(f"  Two-sided p-value  : {perm_results['two_sided_p_value']:.4f}")

    with open("results/stage21/stage21_permutation.json", "w") as fp:
        json.dump(perm_results, fp, indent=2)

    print("Paired permutation test successfully completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
