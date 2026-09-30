"""
Stage 25 - Step 15: Permutation Test (10,000 Sign-Flips)
========================================================
Runs 10,000 paired sign-flip permutation tests on squared error differences:
  diff = (y_true - y_cand)^2 - (y_true - y_ref)^2
Calculates exact two-sided permutation p-value under null hypothesis H0: E[diff] = 0.
Saves to results/stage25/stage25_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.statistical_testing import run_permutation_test

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 15: PERMUTATION TEST (10,000 SIGN-FLIPS)")
    print("=" * 80)

    data = np.load("data/stage25/stage25_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    print("Running 10,000 paired sign-flip permutations...")
    perm_res = run_permutation_test(
        y_true,
        y_cand_raw,
        y_s21_champ,
        n_perm=10000,
        seed=42
    )

    print(f"  Observed delta SSE      : {perm_res['observed_stat_delta_sse']:+.4f}")
    print(f"  Permutation null mean   : {perm_res['mean_perm_stat']:+.4f}")
    print(f"  Permutation null std    : {perm_res['std_perm_stat']:.4f}")
    print(f"  Exact permutation p-val : {perm_res['permutation_p_value']:.4f}")

    with open("results/stage25/stage25_permutation.json", "w") as fp:
        json.dump(perm_res, fp, indent=2)

    print("\nPermutation test completed and saved to results/stage25/stage25_permutation.json.")
    print("=" * 80)

if __name__ == "__main__":
    main()
