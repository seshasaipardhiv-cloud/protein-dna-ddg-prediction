"""
Stage 24 - Step 04: Rebuild Dedicated Protein Pairwise Dataset
==============================================================
Per Stage 24 Section 8:
  Constructs a dedicated protein mutation landscape.
  Pairs formed ONLY within training folds:
    - Strong rank pairs (|Δy| >= 1.5 kcal/mol)
    - Moderate rank pairs (0.5 <= |Δy| < 1.5 kcal/mol)
    - Weak rank pairs (0.15 <= |Δy| < 0.5 kcal/mol)
Saves to data/stage24/pairwise_protein_train.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 04: REBUILD PROTEIN PAIRWISE DATASET")
    print("=" * 80)

    # 1. Load protein training dataset
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    assert len(df_train) == 850, f"Expected 850 protein mutations, got {len(df_train)}"

    y = df_train['normalized_ddg_median'].values.astype(np.float32)
    folds = df_train['fold'].values.astype(int)
    pdbs = df_train['pdb_id'].values

    # 2. Load 78-dim protein mutation state
    X_train = np.load("data/stage21/mutation_state_train.npz")['X']
    assert X_train.shape == (850, 78), f"Expected (850, 78), got {X_train.shape}"

    # Verify is_protein flag
    assert np.all(X_train[:, 19] == 1.0), "Expected is_protein == 1.0 for all protein mutations"

    # 3. Sample within-fold pairs
    rng = np.random.RandomState(42)
    strong_pairs = []
    moderate_pairs = []
    weak_pairs = []

    for f in range(5):
        f_idx = np.where(folds == f)[0]
        for _ in range(4000):
            i = rng.choice(f_idx)
            j = rng.choice(f_idx)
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
    pair_folds = np.array([p[6] for p in selected], dtype=np.int32)

    # Verify zero leakage across folds
    for a, b, pf in zip(idx_a, idx_b, pair_folds):
        assert folds[a] == pf, "Fold leakage in idx_a!"
        assert folds[b] == pf, "Fold leakage in idx_b!"
        assert pdbs[a] != "" and pdbs[b] != ""

    print(f"Total protein training pairs: {len(selected)}")
    print(f"  Strong pairs (|Δy| >= 1.5)        : {min(len(strong_pairs), n_target)}")
    print(f"  Moderate pairs (0.5 <= |Δy| < 1.5): {min(len(moderate_pairs), n_target)}")
    print(f"  Weak pairs (0.15 <= |Δy| < 0.5)   : {min(len(weak_pairs), n_target)}")

    np.savez_compressed(
        "data/stage24/pairwise_protein_train.npz",
        idx_a=idx_a,
        idx_b=idx_b,
        target_rank=target_rank,
        target_diff=target_diff,
        abs_diff=abs_diff,
        weights=weights,
        folds=pair_folds,
        X_train=X_train,
        y_train=y,
        sample_folds=folds
    )

    summary = {
        "partner": "protein",
        "n_samples": 850,
        "n_pairs": len(selected),
        "strong_pairs": min(len(strong_pairs), n_target),
        "moderate_pairs": min(len(moderate_pairs), n_target),
        "weak_pairs": min(len(weak_pairs), n_target),
        "zero_cross_fold_leakage": True
    }

    with open("results/stage24/stage24_protein_pairs_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Dedicated protein pairwise dataset successfully created.")
    print("=" * 80)

if __name__ == "__main__":
    main()
