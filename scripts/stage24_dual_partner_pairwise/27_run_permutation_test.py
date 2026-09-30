"""
Stage 24 - Step 27: Paired Permutation Test
===========================================
Per Section 33:
  Runs 10,000 paired sign-flip permutation iterations testing H0:
  Candidate and Champion error distributions are symmetric.
Saves to results/stage24/stage24_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.statistical_testing import run_permutation_test

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 27: PAIRED PERMUTATION TEST (10,000 ITERATIONS)")
    print("=" * 80)

    data = np.load("data/stage24/stage24_final_predictions.npz")
    y_true = data['y_true']
    y_cand_raw = data['y_cand_raw']
    y_s21_champ = data['y_s21_champ']

    perm_res = run_permutation_test(
        y_true, y_cand_raw, y_s21_champ,
        n_perm=10000, seed=42
    )

    print("Permutation Test Results (N=10,000):")
    print(f"  Observed ΔSSE : {perm_res['observed_delta_sse']:+.4f}")
    print(f"  Null Mean     : {perm_res['perm_mean']:.4f}")
    print(f"  Null Std      : {perm_res['perm_std']:.4f}")
    print(f"  Permutation p : {perm_res['permutation_p_value']:.4f}")

    with open("results/stage24/stage24_permutation.json", "w") as fp:
        json.dump(perm_res, fp, indent=2)

    print("Permutation test saved to results/stage24/stage24_permutation.json")
    print("=" * 80)

if __name__ == "__main__":
    main()
