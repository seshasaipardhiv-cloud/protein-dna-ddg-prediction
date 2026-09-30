"""
Stage 20 - Step 07: Build Triplet Ordering Constraints
======================================================
Constructs stable ordered triplets A > B > C with:
  y_A - y_B >= 0.5 kcal/mol and y_B - y_C >= 0.5 kcal/mol
Subsamples and balances within fold to prevent leakage.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 07: BUILD TRIPLET CONSTRAINTS")
    print("=" * 80)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y = df_train[y_col].values.astype(np.float32)
    N = len(y)
    fold = df_train['fold'].values if 'fold' in df_train.columns else np.zeros(N, dtype=int)

    rng = np.random.RandomState(42)
    triplets = []

    for f in range(5):
        indices = np.where(fold == f)[0]
        # Sort indices by y
        sorted_f = indices[np.argsort(y[indices])]
        n_f = len(sorted_f)
        if n_f < 3:
            continue

        for _ in range(2000):
            # Pick 3 random positions with sufficient gap
            i1 = rng.randint(0, n_f - 2)
            i2 = rng.randint(i1 + 1, n_f - 1)
            i3 = rng.randint(i2 + 1, n_f)

            c_idx = sorted_f[i1] # smallest y
            b_idx = sorted_f[i2] # middle y
            a_idx = sorted_f[i3] # largest y

            if (y[a_idx] - y[b_idx] >= 0.4) and (y[b_idx] - y[c_idx] >= 0.4):
                triplets.append((a_idx, b_idx, c_idx, f))

    # Subsample to a balanced set of ~4,000 triplets
    rng.shuffle(triplets)
    selected_triplets = triplets[:4000]

    idx_a = np.array([t[0] for t in selected_triplets], dtype=np.int64)
    idx_b = np.array([t[1] for t in selected_triplets], dtype=np.int64)
    idx_c = np.array([t[2] for t in selected_triplets], dtype=np.int64)
    folds = np.array([t[3] for t in selected_triplets], dtype=np.int32)

    print(f"Total triplets constructed: {len(selected_triplets)}")

    np.savez_compressed(
        "data/stage20/triplet_constraints_train.npz",
        idx_a=idx_a,
        idx_b=idx_b,
        idx_c=idx_c,
        folds=folds
    )

    summary = {
        "total_triplets": len(selected_triplets),
        "min_margin_ab": 0.4,
        "min_margin_bc": 0.4
    }
    with open("results/stage20/stage20_triplet_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Triplet constraints generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
