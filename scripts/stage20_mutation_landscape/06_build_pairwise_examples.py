"""
Stage 20 - Step 06: Build Pairwise Learning Examples
====================================================
Constructs pairwise training examples (i, j) with:
  - Strong pairs (|delta_y| >= 1.5 kcal/mol)
  - Moderate pairs (0.5 <= |delta_y| < 1.5 kcal/mol)
  - Weak pairs (0.15 <= |delta_y| < 0.5 kcal/mol)
  - Balanced subsampling and pair confidence weighting
Saves pairwise datasets in data/stage20/.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 06: BUILD PAIRWISE EXAMPLES")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y = df_train[y_col].values.astype(np.float32)
    N = len(y)

    # 5-fold grouping if available
    fold = df_train['fold'].values if 'fold' in df_train.columns else np.zeros(N, dtype=int)
    pdb = df_train['pdb_id'].values if 'pdb_id' in df_train.columns else df_train['complex_id'].values

    # Generate candidate pairs
    rng = np.random.RandomState(42)

    strong_pairs = []
    moderate_pairs = []
    weak_pairs = []

    # Sample within-fold pairs to ensure clean fold isolation
    for f in range(5):
        fold_indices = np.where(fold == f)[0]
        n_f = len(fold_indices)
        for _ in range(3000):
            i = rng.choice(fold_indices)
            j = rng.choice(fold_indices)
            if i == j:
                continue

            dy = float(y[i] - y[j])
            abs_dy = abs(dy)
            label = 1.0 if dy > 0 else 0.0

            if abs_dy >= 1.5:
                strong_pairs.append((i, j, label, dy, abs_dy, 1.0, f))
            elif abs_dy >= 0.5:
                moderate_pairs.append((i, j, label, dy, abs_dy, 0.7, f))
            elif abs_dy >= 0.15:
                weak_pairs.append((i, j, label, dy, abs_dy, 0.4, f))

    # Balance counts
    n_target = min(len(strong_pairs), 4000)
    rng.shuffle(strong_pairs)
    rng.shuffle(moderate_pairs)
    rng.shuffle(weak_pairs)

    selected = strong_pairs[:n_target] + moderate_pairs[:n_target] + weak_pairs[:n_target]
    rng.shuffle(selected)

    idx_a = np.array([p[0] for p in selected], dtype=np.int64)
    idx_b = np.array([p[1] for p in selected], dtype=np.int64)
    target_rank = np.array([p[2] for p in selected], dtype=np.float32)
    target_diff = np.array([p[3] for p in selected], dtype=np.float32)
    abs_diff = np.array([p[4] for p in selected], dtype=np.float32)
    weights = np.array([p[5] for p in selected], dtype=np.float32)
    folds = np.array([p[6] for p in selected], dtype=np.int32)

    print(f"Total balanced pairs: {len(selected)}")
    print(f"  Strong pairs (|dy| >= 1.5)    : {min(len(strong_pairs), n_target)}")
    print(f"  Moderate pairs (0.5 <= |dy| < 1.5): {min(len(moderate_pairs), n_target)}")
    print(f"  Weak pairs (0.15 <= |dy| < 0.5)  : {min(len(weak_pairs), n_target)}")

    np.savez_compressed(
        "data/stage20/pairwise_examples_train.npz",
        idx_a=idx_a,
        idx_b=idx_b,
        target_rank=target_rank,
        target_diff=target_diff,
        abs_diff=abs_diff,
        weights=weights,
        folds=folds
    )

    summary = {
        "total_pairs": len(selected),
        "strong_pairs": min(len(strong_pairs), n_target),
        "moderate_pairs": min(len(moderate_pairs), n_target),
        "weak_pairs": min(len(weak_pairs), n_target)
    }
    with open("results/stage20/stage20_pairwise_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Pairwise examples generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
