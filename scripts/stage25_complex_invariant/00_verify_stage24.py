"""
Stage 25 - Step 00: Verify Stage 24 Artifacts & Baseline Integrity
===================================================================
Audits prerequisite artifacts from Stage 24:
  - Stage 24 Result file
  - Stage 24 Predictions
  - Stage 24 Ablation matrix
  - Baseline feature files
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 00: VERIFY STAGE 24 ARTIFACTS & INTEGRITY")
    print("=" * 80)

    required_paths = [
        "results/stage24/STAGE24_RESULT.txt",
        "results/stage24/STAGE24_PREDICTIONS.csv",
        "results/stage24/STAGE24_ABLATION_MATRIX.md",
        "data/stage21/stage21_final_predictions.npz",
        "data/stage23/stage23_final_predictions.npz",
        "data/stage21/mutation_state_train.npz",
        "data/stage21/mutation_state_bench.npz"
    ]

    for path in required_paths:
        assert os.path.exists(path), f"Missing required prerequisite: {path}"
        print(f"  [OK] {path} verified.")

    # Check Stage 24 verdict
    with open("results/stage24/STAGE24_RESULT.txt", "r") as fp:
        res_txt = fp.read()
    assert "KEEP STAGE21 CHAMPION" in res_txt, "Stage 24 expected KEEP STAGE21 CHAMPION"
    print("  [OK] Stage 24 result confirmed: KEEP STAGE21 CHAMPION.")
    print("=" * 80)

if __name__ == "__main__":
    main()
