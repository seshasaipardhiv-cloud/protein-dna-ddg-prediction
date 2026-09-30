"""
Stage 22 - Step 06: Build Champion Uncertainty & Support Density Features
=========================================================================
Computes champion uncertainty, prediction magnitude, and mutation-space support:
  1. Champion magnitude: |y_champ|
  2. Champion squared: y_champ^2
  3. Support density (density of training mutations in neighborhood)
  4. Local dispersion
  5. Distance to nearest training mutation (top1_dist)
  6. Mean distance to top-5 training mutations
Saves data/stage22/champion_uncertainty_features.npz.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 06: BUILD CHAMPION UNCERTAINTY & SUPPORT FEATURES")
    print("=" * 80)

    # 1. Load predictions and neighborhoods
    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    y_champ_oof = pred_data['y_champ_oof']
    y_champ_bench = pred_data['y_champ_bench']

    neigh_train = np.load("data/stage20/neighborhoods_train.npz")
    neigh_bench = np.load("data/stage20/neighborhoods_bench.npz")

    supp_train = neigh_train['support_density'].reshape(-1, 1)
    disp_train = neigh_train['support_mean_dist'].reshape(-1, 1)
    top1_dist_train = neigh_train['top1_dist'].reshape(-1, 1)
    top5_dist_train = np.mean(neigh_train['top5_dist'], axis=1, keepdims=True)

    supp_bench = neigh_bench['support_density'].reshape(-1, 1)
    disp_bench = neigh_bench['support_mean_dist'].reshape(-1, 1)
    top1_dist_bench = neigh_bench['top1_dist'].reshape(-1, 1)
    top5_dist_bench = np.mean(neigh_bench['top5_dist'], axis=1, keepdims=True)

    # 2. Assemble feature matrices
    U_train = np.column_stack([
        np.abs(y_champ_oof),
        y_champ_oof ** 2,
        supp_train,
        disp_train,
        top1_dist_train,
        top5_dist_train
    ]).astype(np.float32)

    U_bench = np.column_stack([
        np.abs(y_champ_bench),
        y_champ_bench ** 2,
        supp_bench,
        disp_bench,
        top1_dist_bench,
        top5_dist_bench
    ]).astype(np.float32)

    print(f"Train uncertainty features shape: {U_train.shape}")
    print(f"Bench uncertainty features shape: {U_bench.shape}")

    np.savez_compressed(
        "data/stage22/champion_uncertainty_features.npz",
        U_train=U_train,
        U_bench=U_bench,
        feature_names=["abs_y_champ", "y_champ_sq", "support_density", "dispersion", "top1_dist", "mean_top5_dist"]
    )

    print("Champion uncertainty and support features successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
