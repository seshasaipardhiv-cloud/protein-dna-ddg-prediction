"""
Stage 22 - Step 20: Run Paired Permutation Test (10,000 Permutations)
====================================================================
Performs 10,000 paired sign-flip permutations under H0 (null hypothesis:
  the candidate and Stage 21 champion have exchangeable squared errors).
Computes exact two-sided permutation p-value.
Saves results/stage22/stage22_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.statistical_testing import run_permutation_test

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 20: RUN PAIRED PERMUTATION TEST (10,000 PERMUTATIONS)")
    print("=" * 80)

    data = np.load("data/stage22/stage22_final_predictions.npz")
    y_true = data['y_true']
    y_cand = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    print(f"Executing 10,000 paired permutations on N={len(y_true)} mutations...")
    perm_res = run_permutation_test(y_true, y_cand, y_s21_champ, n_perm=10000, seed=42)

    print("\nPermutation Test Results (10,000 Permutations under H0):")
    print(f"  Observed ΔSSE      : {perm_res['observed_delta_sse']:+.4f}")
    print(f"  Null Mean ΔSSE     : {perm_res['null_mean']:+.4f}")
    print(f"  Null Std ΔSSE      : {perm_res['null_sd']:.4f}")
    print(f"  Two-sided p-value  : {perm_res['two_sided_p_value']:.4f}")

    with open("results/stage22/stage22_permutation.json", "w") as fp:
        json.dump(perm_res, fp, indent=2)

    print("Paired permutation test successfully completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
