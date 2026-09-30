"""
Stage 26 - Step 30: Run 10,000 Paired Permutation / Sign-Flip Tests
==================================================================
Runs 10,000 paired sign-flip permutation tests comparing raw Stage 26 vs Stage 25 champion.
Calculates exact empirical p-value.
Outputs results/stage26/stage26_permutation.json.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage26.statistical_testing import run_permutation_test

def execute_permutation():
    print("=" * 80)
    print("STAGE 26 - STEP 30: RUN 10,000 PAIRED PERMUTATION TESTS")
    print("=" * 80)

    pred_data = np.load("data/stage26/stage26_final_predictions.npz")
    y_true = pred_data['y_true']
    y_stage25 = pred_data['y_stage25']
    y_cand_raw = pred_data['y_cand_raw']

    perm_results = run_permutation_test(
        y_true, y_cand_raw, y_stage25, n_perm=10000, seed=42
    )

    print("Permutation Evaluation (10,000 sign-flips):")
    print(f"  Observed Delta SSE : {perm_results['observed_stat_delta_sse']:+.4f}")
    print(f"  Permutation Mean   : {perm_results['mean_perm_stat']:+.4f}")
    print(f"  Permutation Std    : {perm_results['std_perm_stat']:.4f}")
    print(f"  Permutation p-value: {perm_results['permutation_p_str']}")

    out_file = "results/stage26/stage26_permutation.json"
    with open(out_file, "w") as f:
        json.dump(perm_results, f, indent=2)

    print(f"Saved permutation analysis to {out_file}")
    print("Step 30 complete.")
    print("=" * 80)

if __name__ == '__main__':
    execute_permutation()
