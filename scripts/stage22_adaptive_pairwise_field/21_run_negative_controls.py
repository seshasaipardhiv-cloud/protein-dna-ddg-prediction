"""
Stage 22 - Step 21: Run Negative Controls
=========================================
Evaluates 4 mandatory negative controls on the benchmark:
  1. Random Alpha: matched in mean, std, and [0, 0.30] range
  2. Shuffled Alpha: random permutation of learned alpha across mutations
  3. Random Pairwise Correction: matched Gaussian noise
  4. Wrong-Neighbor Correction: cyclic shift of pairwise correction
Demonstrates whether gain over Stage 21 (0.2570) requires genuine contextual reliability.
Saves results/stage22/stage22_negative_controls.csv and .json.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage22.negative_controls import (
    generate_random_alpha,
    generate_shuffled_alpha,
    generate_random_pairwise_correction,
    generate_wrong_neighbor_correction
)

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 21: RUN NEGATIVE CONTROLS")
    print("=" * 80)

    # 1. Load data
    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_true = pred_data['y_true_bench']
    y_champ = pred_data['y_champ_bench']
    r_pw = pred_data['r_pw_bench']
    y_s21_champ = pred_data['y_s21_bench']

    s22_data = np.load("data/stage22/benchmark_stage22_predictions.npz")
    alpha_real = s22_data['alpha_bench']
    r_orth = s22_data['r_orth_bench']

    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s21 = float(np.sum((y_true - y_s21_champ) ** 2))
    r2_s21 = 1.0 - (sse_s21 / sst)

    # Generate controls
    alpha_rand = generate_random_alpha(alpha_real, seed=42)
    alpha_shuff = generate_shuffled_alpha(alpha_real, seed=42)
    r_pw_rand = generate_random_pairwise_correction(r_pw, seed=42)
    r_pw_wrong = generate_wrong_neighbor_correction(r_pw, shift=17)

    beta = 0.05
    controls = {
        "Primary Stage 22 (Real Alpha + Orthogonal)": y_champ + alpha_real * r_pw + beta * r_orth,
        "Control 1: Random Alpha (Matched Stats)": y_champ + alpha_rand * r_pw + beta * r_orth,
        "Control 2: Shuffled Alpha": y_champ + alpha_shuff * r_pw + beta * r_orth,
        "Control 3: Random Pairwise Correction": y_champ + alpha_real * r_pw_rand + beta * r_orth,
        "Control 4: Wrong-Neighbor Correction": y_champ + alpha_real * r_pw_wrong + beta * r_orth
    }

    records = []
    print(f"{'Experiment':<46} | {'Capital R²':<12} | {'Pearson r':<10} | {'SSE':<10} | {'ΔSSE vs S21':<12}")
    print("-" * 98)

    for name, y_p in controls.items():
        sse_c = float(np.sum((y_true - y_p) ** 2))
        r2_c = 1.0 - (sse_c / sst)
        r_c = float(np.corrcoef(y_true, y_p)[0, 1])
        d_sse = sse_c - sse_s21
        d_r2 = r2_c - r2_s21

        records.append({
            "name": name,
            "capital_r2": r2_c,
            "pearson_r": r_c,
            "sse": sse_c,
            "delta_sse": d_sse,
            "delta_r2": d_r2
        })

        print(f"{name:<46} | {r2_c:12.6f} | {r_c:10.4f} | {sse_c:10.4f} | {d_sse:+12.4f}")

    df_ctrl = pd.DataFrame(records)
    df_ctrl.to_csv("results/stage22/stage22_negative_controls.csv", index=False)

    with open("results/stage22/stage22_negative_controls.json", "w") as fp:
        json.dump(records, fp, indent=2)

    print("Negative controls evaluation successfully completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
