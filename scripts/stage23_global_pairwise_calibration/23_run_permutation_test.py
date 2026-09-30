"""
Stage 23 - Step 23: Run 10,000 Paired Permutation Test
=====================================================
Runs 10,000 paired sign-flip iterations testing exchangeability of errors
between Raw Stage 23 Candidate and Stage 21 alpha=0.15 Working Champion.
Reports exact two-sided p-value.
Saves to results/stage23/stage23_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23.statistical_testing import run_permutation_test

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 23: RUN 10,000 PAIRED PERMUTATION TEST")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data['y_true']
    y_s21_champ = data['y_s21_champ']
    y_cand_raw = data['y_cand_raw']

    print(f"Executing 10,000 Sign-Flip Permutation Iterations (N={len(y_true)})...")
    perm_res = run_permutation_test(y_true, y_cand_raw, y_s21_champ, n_perm=10000, seed=42)

    print("\nPermutation Test Results (H0: Exchangeable Squared Errors):")
    print(f"  Observed ΔSSE       : {perm_res['observed_delta_sse']:+.4f} kcal²/mol²")
    print(f"  Null Mean ΔSSE      : {perm_res['mean_null_sse']:+.4f} (Std: {perm_res['std_null_sse']:.4f})")
    print(f"  Two-sided p-value   : {perm_res['p_value_str']}")

    with open("results/stage23/stage23_permutation.json", "w") as fp:
        json.dump(perm_res, fp, indent=2)

    print("\nPermutation test completed successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
