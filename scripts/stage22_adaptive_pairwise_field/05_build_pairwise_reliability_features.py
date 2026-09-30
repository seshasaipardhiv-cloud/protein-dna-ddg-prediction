"""
Stage 22 - Step 05: Build Pairwise Reliability Features
=======================================================
Computes pairwise reliability features for train OOF (850,) and benchmark (976,):
  1. Pairwise score magnitude: |z_i|
  2. Pairwise correction magnitude: |r_pw_i| = |z_i - y_champ_i|
  3. Pairwise margin M_i = mean_{j in top5}(z_i - z_j) and |M_i|
  4. Pairwise agreement score A_i = -Var(z_i across local estimates / folds)
  5. Directional consensus with neighborhood
Saves data/stage22/pairwise_reliability_features.npz.
"""

import os
import sys
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 05: BUILD PAIRWISE RELIABILITY FEATURES")
    print("=" * 80)

    # 1. Load predictions and neighborhoods
    pred_data = np.load("data/stage22/stage21_champion_predictions.npz")
    z_oof = pred_data['z_oof']
    r_pw_oof = pred_data['r_pw_oof']
    bench_z = pred_data['bench_z']
    r_pw_bench = pred_data['r_pw_bench']

    pw_data = np.load("data/stage21/pairwise_predictions.npz")
    bench_z_folds = pw_data['bench_z_folds'] # (5, 976)

    neigh_train = np.load("data/stage20/neighborhoods_train.npz")
    neigh_bench = np.load("data/stage20/neighborhoods_bench.npz")

    top5_idx_train = neigh_train['top5_idx'] # (850, 5)
    top5_idx_bench = neigh_bench['top5_idx'] # (976, 5)

    # 2. Compute margin M_i for train OOF
    # For train, top5_idx refers to indices in train set
    train_margins = []
    for i in range(len(z_oof)):
        nbrs = top5_idx_train[i]
        diffs = z_oof[i] - z_oof[nbrs]
        train_margins.append(float(np.mean(diffs)))
    train_margin = np.array(train_margins, dtype=np.float32)

    # For benchmark, top5_idx refers to nearest train neighbors
    bench_margins = []
    for i in range(len(bench_z)):
        nbrs = top5_idx_bench[i]
        diffs = bench_z[i] - z_oof[nbrs]
        bench_margins.append(float(np.mean(diffs)))
    bench_margin = np.array(bench_margins, dtype=np.float32)

    # 3. Compute agreement score A_i
    # On benchmark: negative variance across 5 fold models
    bench_var = np.var(bench_z_folds, axis=0).astype(np.float32)
    bench_agreement = -bench_var

    # On train OOF: variance across neighbor scores as proxy for local stability
    train_vars = []
    for i in range(len(z_oof)):
        nbrs = top5_idx_train[i]
        train_vars.append(float(np.var(z_oof[nbrs])))
    train_var = np.array(train_vars, dtype=np.float32)
    train_agreement = -train_var

    # 4. Assemble feature matrices
    # Cols: [ |z|, |r_pw|, margin, |margin|, agreement, local_var ]
    F_train = np.column_stack([
        np.abs(z_oof),
        np.abs(r_pw_oof),
        train_margin,
        np.abs(train_margin),
        train_agreement,
        train_var
    ]).astype(np.float32)

    F_bench = np.column_stack([
        np.abs(bench_z),
        np.abs(r_pw_bench),
        bench_margin,
        np.abs(bench_margin),
        bench_agreement,
        bench_var
    ]).astype(np.float32)

    print(f"Train reliability features shape: {F_train.shape}")
    print(f"Bench reliability features shape: {F_bench.shape}")

    np.savez_compressed(
        "data/stage22/pairwise_reliability_features.npz",
        F_train=F_train,
        F_bench=F_bench,
        feature_names=["abs_z", "abs_r_pw", "margin", "abs_margin", "agreement", "local_variance"]
    )

    print("Pairwise reliability features successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
