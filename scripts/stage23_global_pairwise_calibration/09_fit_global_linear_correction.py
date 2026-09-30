"""
Stage 23 - Step 09: Fit & Compare Global Linear Corrections on OOF
==================================================================
Compares three primary linear alpha candidates BEFORE touching benchmark:
  A: Stage 21 historical alpha = 0.05
  B: OOF-derived optimal alpha* (from Step 07)
  C: Foldwise-shrunk alpha (from Step 08)
Also compares against the historical diagnostic alpha = 0.15 on training OOF.
Saves to results/stage23/stage23_global_linear_comparison.json.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 09: COMPARE GLOBAL LINEAR CORRECTIONS ON OOF")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    y_train = data['y_train']
    y_champ_oof = data['y_champ_oof']
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    with open("results/stage23/stage23_oof_optimal_alpha.json", "r") as fp:
        opt_data = json.load(fp)
    alpha_star = opt_data['alpha_star']

    with open("results/stage23/stage23_foldwise_alpha.json", "r") as fp:
        fold_data = json.load(fp)
    alpha_shrunk = fold_data['alpha_shrunk']

    sst_train = float(np.sum((y_train - np.mean(y_train)) ** 2))
    sse_champ = float(np.sum(r ** 2))
    r2_champ = 1.0 - (sse_champ / sst_train)

    candidates = {
        "A_historical_005": 0.05,
        "B_oof_optimal": alpha_star,
        "C_foldwise_shrunk": alpha_shrunk,
        "Ref_diagnostic_015": 0.15
    }

    results = []
    print(f"{'Model':<22} | {'Alpha':<8} | {'OOF SSE':<10} | {'ΔSSE vs Base':<12} | {'OOF Capital R²':<14} | {'ΔR²':<10}")
    print("-" * 85)

    for name, a in candidates.items():
        y_pred = y_champ_oof + a * p
        sse_a = float(np.sum((y_train - y_pred) ** 2))
        r2_a = 1.0 - (sse_a / sst_train)
        d_sse = sse_a - sse_champ
        d_r2 = r2_a - r2_champ

        # Also calculate cross-fold out-of-fold generalization
        fold_sses = []
        for f in range(5):
            val_m = (folds == f)
            fold_sses.append(float(np.sum((y_train[val_m] - y_pred[val_m]) ** 2)))

        results.append({
            "name": name,
            "alpha": float(a),
            "sse": sse_a,
            "delta_sse": d_sse,
            "capital_r2": r2_a,
            "delta_r2": d_r2,
            "fold_sses": fold_sses
        })

        print(f"{name:<22} | {a:<8.5f} | {sse_a:<10.4f} | {d_sse:<+12.4f} | {r2_a:<14.6f} | {d_r2:<+10.6f}")

    with open("results/stage23/stage23_global_linear_comparison.json", "w") as fp:
        json.dump(results, fp, indent=2)

    print("\nGlobal linear corrections compared strictly on training OOF data.")
    print("=" * 80)

if __name__ == "__main__":
    main()
