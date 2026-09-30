"""
Stage 23 - Step 08: Foldwise Alpha Analysis & Shrinkage
======================================================
Analyzes alpha stability across the 5 PDB GroupKFolds:
  1. Computes alpha_k for each validation fold k in {0, 1, 2, 3, 4}
  2. Computes alpha_train_k (leave-one-fold-out)
  3. Reports mean, median, std, min, max across folds
  4. Fits foldwise-shrunk alpha
Saves to results/stage23/stage23_foldwise_alpha.json.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 08: FOLDWISE ALPHA ANALYSIS & SHRINKAGE")
    print("=" * 80)

    # 1. Load data
    data = np.load("data/stage23/pairwise_residual_dataset.npz")
    r = data['residuals']
    p = data['p_train']
    folds = data['folds']

    alpha_val_list = []
    alpha_train_list = []

    print(f"{'Fold':<6} | {'N_val':<6} | {'alpha_val':<12} | {'alpha_train':<12}")
    print("-" * 45)

    for f in range(5):
        val_mask = (folds == f)
        train_mask = (folds != f)

        # Alpha on val fold
        denom_v = np.sum(p[val_mask] ** 2)
        a_v = float(np.sum(p[val_mask] * r[val_mask]) / denom_v) if denom_v > 1e-12 else 0.0

        # Alpha on train folds
        denom_t = np.sum(p[train_mask] ** 2)
        a_t = float(np.sum(p[train_mask] * r[train_mask]) / denom_t) if denom_t > 1e-12 else 0.0

        alpha_val_list.append(a_v)
        alpha_train_list.append(a_t)

        print(f"Fold {f:<2} | {int(np.sum(val_mask)):<6} | {a_v:<12.5f} | {a_t:<12.5f}")

    mean_a_val = float(np.mean(alpha_val_list))
    med_a_val = float(np.median(alpha_val_list))
    std_a_val = float(np.std(alpha_val_list))
    min_a_val = float(np.min(alpha_val_list))
    max_a_val = float(np.max(alpha_val_list))

    mean_a_train = float(np.mean(alpha_train_list))
    med_a_train = float(np.median(alpha_train_list))
    std_a_train = float(np.std(alpha_train_list))

    # Foldwise shrunk alpha: James-Stein style shrinkage toward prior 0.08
    prior_alpha = 0.08
    shrink_factor = 1.0 / (1.0 + (std_a_val ** 2) / 0.01)
    alpha_shrunk = float(shrink_factor * mean_a_val + (1.0 - shrink_factor) * prior_alpha)

    print("\nFoldwise Alpha Statistics:")
    print(f"  Validation Alphas : {[round(x, 5) for x in alpha_val_list]}")
    print(f"  Val Alpha Mean    : {mean_a_val:.5f} (Std: {std_a_val:.5f}, Median: {med_a_val:.5f})")
    print(f"  Val Alpha Range   : [{min_a_val:.5f}, {max_a_val:.5f}]")
    print(f"  Train Fold Mean   : {mean_a_train:.5f} (Std: {std_a_train:.5f})")
    print(f"  Foldwise Shrunk α : {alpha_shrunk:.5f}")

    summary = {
        "alpha_val_list": alpha_val_list,
        "alpha_train_list": alpha_train_list,
        "val_mean": mean_a_val,
        "val_median": med_a_val,
        "val_std": std_a_val,
        "val_min": min_a_val,
        "val_max": max_a_val,
        "train_mean": mean_a_train,
        "train_median": med_a_train,
        "train_std": std_a_train,
        "alpha_shrunk": alpha_shrunk
    }

    with open("results/stage23/stage23_foldwise_alpha.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nFoldwise alpha analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
