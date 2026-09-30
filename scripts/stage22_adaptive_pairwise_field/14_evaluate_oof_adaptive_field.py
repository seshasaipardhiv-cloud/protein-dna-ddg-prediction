"""
Stage 22 - Step 14: Evaluate OOF Adaptive Field Performance
===========================================================
Evaluates OOF performance on training set (N=850) across configurations:
  - Baseline Stage 21 (alpha = 0.15)
  - Adaptive alpha only
  - Adaptive alpha + orthogonal residual (beta = 0.05)
Confirms model selection without any benchmark feedback.
Saves results/stage22/stage22_oof_evaluation.json.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 14: EVALUATE OOF ADAPTIVE FIELD PERFORMANCE")
    print("=" * 80)

    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_train = pred_data['y_train']
    y_champ_oof = pred_data['y_champ_oof']
    r_pw_oof = pred_data['r_pw_oof']
    y_s21_oof = pred_data['y_s21_oof']

    adapt_oof = np.load("data/stage22/oof_adaptive_predictions.npz")
    alpha_oof = adapt_oof['alpha_oof']
    r_orth_oof = adapt_oof['r_orth_oof']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))

    # 1. Baseline Stage 21 (alpha = 0.15)
    sse_s21 = float(np.sum((y_train - y_s21_oof) ** 2))
    r2_s21 = 1.0 - (sse_s21 / sst_train)
    r_s21 = float(np.corrcoef(y_train, y_s21_oof)[0, 1])

    # 2. Adaptive alpha only
    y_adapt_only = y_champ_oof + alpha_oof * r_pw_oof
    sse_adapt = float(np.sum((y_train - y_adapt_only) ** 2))
    r2_adapt = 1.0 - (sse_adapt / sst_train)
    r_adapt = float(np.corrcoef(y_train, y_adapt_only)[0, 1])

    # 3. Full Stage 22: Adaptive alpha + Orthogonal Residual (beta = 0.05)
    beta = 0.05
    y_stage22_oof = y_champ_oof + alpha_oof * r_pw_oof + beta * r_orth_oof
    sse_stage22 = float(np.sum((y_train - y_stage22_oof) ** 2))
    r2_stage22 = 1.0 - (sse_stage22 / sst_train)
    r_stage22 = float(np.corrcoef(y_train, y_stage22_oof)[0, 1])

    print("Training OOF Comparative Performance (N=850):")
    print(f"{'Model':<35} | {'Capital R²':<12} | {'Pearson r':<10} | {'SSE':<12} | {'ΔSSE vs S21':<12}")
    print("-" * 88)
    print(f"{'Stage 21 Baseline (alpha=0.15)':<35} | {r2_s21:12.4f} | {r_s21:10.4f} | {sse_s21:12.4f} | {'+0.0000':<12}")
    print(f"{'Adaptive Alpha Only':<35} | {r2_adapt:12.4f} | {r_adapt:10.4f} | {sse_adapt:12.4f} | {sse_adapt - sse_s21:+12.4f}")
    print(f"{'Stage 22 (Adaptive + Orthogonal)':<35} | {r2_stage22:12.4f} | {r_stage22:10.4f} | {sse_stage22:12.4f} | {sse_stage22 - sse_s21:+12.4f}")

    results = {
        "sst_train": sst_train,
        "beta_chosen": beta,
        "stage21_oof": {
            "r2": r2_s21,
            "r": r_s21,
            "sse": sse_s21
        },
        "adaptive_only_oof": {
            "r2": r2_adapt,
            "r": r_adapt,
            "sse": sse_adapt,
            "delta_sse": sse_adapt - sse_s21
        },
        "stage22_full_oof": {
            "r2": r2_stage22,
            "r": r_stage22,
            "sse": sse_stage22,
            "delta_sse": sse_stage22 - sse_s21
        }
    }

    with open("results/stage22/stage22_oof_evaluation.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("OOF adaptive field evaluation completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
