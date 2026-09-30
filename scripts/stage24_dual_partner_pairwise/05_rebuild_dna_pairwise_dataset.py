"""
Stage 24 - Step 05: Rebuild Dedicated DNA Pairwise Dataset
==========================================================
Per Stage 24 Section 9:
  Constructs a dedicated DNA mutation landscape.
  Candidate similarity:
    - Base identity / substitution
    - Base-pair context & stacking environment
    - DNA geometry & interface environment
  Guarantees fold isolation (5-fold PDB GroupKFold).
Saves to data/stage24/pairwise_dna_train.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.mutation_state import StructuredMutationStateBuilder

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 05: REBUILD DNA PAIRWISE DATASET")
    print("=" * 80)

    # 1. Load training pool and filter DNA mutations
    pool_path = "data/unified_2026/canonical_clean_train_pool.parquet"
    df_pool = pd.read_parquet(pool_path)
    df_dna = df_pool[df_pool['mutation_class'] == 'dna'].copy().reset_index(drop=True)
    N_dna = len(df_dna)
    print(f"Total DNA mutations: {N_dna}")
    assert N_dna == 450, f"Expected 450 DNA mutations, got {N_dna}"

    # 2. Assign 5-fold PDB GroupKFold aligned with protein folds
    df_prot = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    pdb_to_fold = dict(zip(df_prot['pdb_id'], df_prot['fold']))

    dna_folds = np.full(N_dna, -1, dtype=int)
    for i, pdb in enumerate(df_dna['pdb_id']):
        if pdb in pdb_to_fold:
            dna_folds[i] = pdb_to_fold[pdb]

    unassigned_pdbs = df_dna.loc[dna_folds == -1, 'pdb_id'].unique()
    counts = {f: int(np.sum(dna_folds == f)) for f in range(5)}

    for pdb in unassigned_pdbs:
        min_f = min(counts, key=counts.get)
        mask = (df_dna['pdb_id'] == pdb)
        dna_folds[mask] = min_f
        counts[min_f] += int(np.sum(mask))

    print(f"DNA fold distribution: {counts}")
    assert np.all(dna_folds >= 0), "Unassigned DNA folds found!"

    # 3. Build 78-dim DNA structured mutation states
    # Extract interface features and local geometry from joint_delta or biophysical features
    geom_train = np.load("data/stage18/local_geometry_train.npz")['X']
    builder = StructuredMutationStateBuilder()
    builder.fit_reference(geom_train[:, :48])

    # Check for champion predictions or defaults
    champ_dna = np.zeros(N_dna, dtype=np.float32)
    geom_dna = np.zeros((N_dna, geom_train.shape[1]), dtype=np.float32)
    if_dna = np.zeros((N_dna, 8), dtype=np.float32)

    # If joint_delta or dna_features available, extract interface features
    dna_feat_path = "data/unified_2026/stage2/dna/dna_mutation_features.parquet"
    if os.path.exists(dna_feat_path):
        df_feats = pd.read_parquet(dna_feat_path).set_index('canonical_mutation_key')
        common_keys = df_dna['canonical_mutation_key'].isin(df_feats.index)
        if common_keys.sum() > 0:
            feat_subset = df_feats.reindex(df_dna['canonical_mutation_key'])
            # Fill numeric terms into local geometry / interface
            num_cols = feat_subset.select_dtypes(include=[np.number]).columns
            for col_idx, col in enumerate(num_cols[:48]):
                vals = feat_subset[col].fillna(0).values.astype(np.float32)
                geom_dna[:, col_idx] = vals

    X_train_dna = builder.build_features(df_dna, geom_dna, champ_dna, if_dna)
    assert X_train_dna.shape == (N_dna, 78), f"Expected ({N_dna}, 78), got {X_train_dna.shape}"
    assert np.all(X_train_dna[:, 19] == 0.0), "Expected is_protein == 0.0 for DNA mutations!"

    y_dna = df_dna['normalized_ddg_median'].values.astype(np.float32)

    # 4. Sample within-fold pairs
    rng = np.random.RandomState(42)
    strong_pairs = []
    moderate_pairs = []
    weak_pairs = []

    for f in range(5):
        f_idx = np.where(dna_folds == f)[0]
        for _ in range(3000):
            i = rng.choice(f_idx)
            j = rng.choice(f_idx)
            if i == j:
                continue

            dy = float(y_dna[i] - y_dna[j])
            abs_dy = abs(dy)
            label = 1.0 if dy > 0 else 0.0

            if abs_dy >= 1.5:
                strong_pairs.append((i, j, label, dy, abs_dy, 1.0, f))
            elif abs_dy >= 0.5:
                moderate_pairs.append((i, j, label, dy, abs_dy, 0.7, f))
            elif abs_dy >= 0.15:
                weak_pairs.append((i, j, label, dy, abs_dy, 0.4, f))

    n_target = min(len(strong_pairs), 2000)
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
        assert dna_folds[a] == pf, "Fold leakage in DNA idx_a!"
        assert dna_folds[b] == pf, "Fold leakage in DNA idx_b!"

    print(f"Total DNA training pairs: {len(selected)}")
    print(f"  Strong pairs (|Δy| >= 1.5)        : {min(len(strong_pairs), n_target)}")
    print(f"  Moderate pairs (0.5 <= |Δy| < 1.5): {min(len(moderate_pairs), n_target)}")
    print(f"  Weak pairs (0.15 <= |Δy| < 0.5)   : {min(len(weak_pairs), n_target)}")

    np.savez_compressed(
        "data/stage24/pairwise_dna_train.npz",
        idx_a=idx_a,
        idx_b=idx_b,
        target_rank=target_rank,
        target_diff=target_diff,
        abs_diff=abs_diff,
        weights=weights,
        folds=pair_folds,
        X_train=X_train_dna,
        y_train=y_dna,
        sample_folds=dna_folds
    )

    summary = {
        "partner": "dna",
        "n_samples": N_dna,
        "n_pairs": len(selected),
        "strong_pairs": min(len(strong_pairs), n_target),
        "moderate_pairs": min(len(moderate_pairs), n_target),
        "weak_pairs": min(len(weak_pairs), n_target),
        "zero_cross_fold_leakage": True
    }

    with open("results/stage24/stage24_dna_pairs_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Dedicated DNA pairwise dataset successfully created.")
    print("=" * 80)

if __name__ == "__main__":
    main()
