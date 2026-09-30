"""
Stage 24 - Step 00: Verify Stage 23 Artifacts & Prerequisites
============================================================
Verifies that Stage 23 outputs, working champion baseline, and
training/benchmark data files are intact and uncorrupted.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 00: VERIFY STAGE 23 ARTIFACTS & PREREQUISITES")
    print("=" * 80)

    required_files = [
        "data/stage23/stage23_final_predictions.npz",
        "results/stage23/STAGE23_RESULT.txt",
        "results/stage23/STAGE23_REPORT.md",
        "data/unified_2026/canonical_clean_train_pool.parquet",
        "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet",
        "data/stage21/mutation_state_train.npz",
        "data/stage21/mutation_state_bench.npz"
    ]

    for rf in required_files:
        assert os.path.exists(rf), f"Missing required file: {rf}"
        print(f"  [OK] Found {rf}")

    s23_data = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = s23_data['y_true']
    y_s21_champ = s23_data['y_s21_champ']

    assert len(y_true) == 976, f"Expected 976 benchmark targets, got {len(y_true)}"
    assert len(y_s21_champ) == 976, f"Expected 976 champion predictions, got {len(y_s21_champ)}"

    sse = float(np.sum((y_true - y_s21_champ) ** 2))
    r2 = 1.0 - sse / 1444.0118
    print(f"  Verified Working Champion Reference: SSE = {sse:.4f}, R² = {r2:.6f}")
    assert np.isclose(r2, 0.257009, atol=1e-5), f"Unexpected champion R²: {r2}"

    os.makedirs("results/stage24", exist_ok=True)
    os.makedirs("data/stage24", exist_ok=True)
    os.makedirs("figures/stage24", exist_ok=True)
    os.makedirs("results/stage24/figures", exist_ok=True)
    os.makedirs("reports/stage24", exist_ok=True)

    print("Stage 23 artifacts verified. Directory layout created.")
    print("=" * 80)

if __name__ == "__main__":
    main()
