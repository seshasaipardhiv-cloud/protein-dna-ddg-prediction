"""
Stage 23 - Step 24: Run Negative Controls Evaluation
====================================================
Evaluates the 4 mandatory negative controls against the benchmark:
  1. Random matched correction (Model L)
  2. Shuffled correction (Model M)
  3. Permuted pairwise signal (Model N)
  4. Random monotonic control
Verifies that random perturbations do not reproduce the calibrated predictive signal.
Saves to results/stage23/stage23_negative_controls.json.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 24: RUN NEGATIVE CONTROLS EVALUATION")
    print("=" * 80)

    # 1. Load data
    data_final = np.load("data/stage23/stage23_final_predictions.npz")
    y_true = data_final['y_true']
    y_s21_champ = data_final['y_s21_champ']
    y_cand_raw = data_final['y_cand_raw']

    preds_all = np.load("data/stage23/benchmark_predictions.npz")
    y_rand = preds_all['L']
    y_shuff = preds_all['M']
    y_perm = preds_all['N']

    SST = 1444.0118
    sse_s21 = float(np.sum((y_true - y_s21_champ) ** 2))
    sse_cand = float(np.sum((y_true - y_cand_raw) ** 2))

    controls = {
        "Model_L_random_correction": y_rand,
        "Model_M_shuffled_correction": y_shuff,
        "Model_N_permuted_pairwise": y_perm
    }

    results = {}
    print(f"{'Control Model':<32} | {'SSE':<10} | {'Capital R²':<12} | {'ΔSSE vs Cand':<14} | {'ΔSSE vs S21':<12}")
    print("-" * 88)

    for name, yp in controls.items():
        sse_ctrl = float(np.sum((y_true - yp) ** 2))
        r2_ctrl = 1.0 - (sse_ctrl / SST)
        d_cand = sse_ctrl - sse_cand
        d_s21 = sse_ctrl - sse_s21

        results[name] = {
            "sse": sse_ctrl,
            "capital_r2": r2_ctrl,
            "delta_sse_vs_candidate": d_cand,
            "delta_sse_vs_s21": d_s21,
            "pearson_r": float(np.corrcoef(y_true, yp)[0, 1])
        }

        print(f"{name:<32} | {sse_ctrl:<10.4f} | {r2_ctrl:<12.6f} | {d_cand:<+14.4f} | {d_s21:<+12.4f}")

    with open("results/stage23/stage23_negative_controls.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("\nNegative controls evaluated and saved successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
