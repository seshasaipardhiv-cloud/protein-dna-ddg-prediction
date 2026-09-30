"""
Stage 18 - Step 08: Build Leakage-Safe Analog Retrieval Multi-Metric Index
========================================================================
Per Stage 18 Sections 11, 12, 13, 14, & 25:
  1. Builds experimental analog retrieval indices from permissible training and
     independent external pools only.
  2. ZERO benchmark PDB complexes enter the index.
  3. Strict Fold Isolation: For 5-fold PDB GroupKFold OOF evaluation,
     creates 5 fold-specific retrieval indices containing ONLY training fold complexes.
  4. Supports 4 distance metrics:
     - Euclidean
     - Cosine
     - Mahalanobis (covariance regularized)
     - Mechanism-weighted distance
  5. Saves indices to models/stage18/analog_indices.pkl and metadata to
     results/stage18/analog_index_summary.json.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage18_mechanism_analog.analog_retriever import AnalogRetriever



def main():
    print("=" * 80)
    print("STAGE 18 - STEP 08: BUILD LEAKAGE-SAFE ANALOG RETRIEVAL MULTI-METRIC INDEX")
    print("=" * 80)

    # 1. Load Train (850) and Filtered Pretrain (2,263)
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_filt = pd.read_parquet("data/stage18/stage18_filtered_pool.parquet")

    X_train_wt = np.load("data/stage18/wt_mut_features_train.npz")['X']
    X_train_mech = np.load("data/stage18/mechanism_features_train.npz")['full']
    X_train_geom = np.load("data/stage18/local_geometry_train.npz")['X']
    X_train_all = np.column_stack([X_train_wt, X_train_mech, X_train_geom])
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)

    X_filt_wt = np.load("data/stage18/wt_mut_features_pretrain_filtered.npz")['X']
    X_filt_mech = np.load("data/stage18/mechanism_features_pretrain_filtered.npz")['full']
    X_filt_geom = np.load("data/stage18/local_geometry_pretrain_filtered.npz")['X']
    X_filt_all = np.column_stack([X_filt_wt, X_filt_mech, X_filt_geom])
    y_filt = df_filt['target'].values.astype(np.float32)

    # Combined Permissible Pool (850 + 2,263 = 3,113 mutations)
    X_full_pool = np.vstack([X_train_all, X_filt_all])
    y_full_pool = np.concatenate([y_train, y_filt])

    meta_train = pd.DataFrame({
        "mutation_id": df_train['mutation_id'],
        "pdb_id": df_train['pdb_id'].str.upper(),
        "source": "train_850",
        "is_protein": True,
        "y": y_train
    })
    meta_filt = pd.DataFrame({
        "mutation_id": df_filt['canonical_key'],
        "pdb_id": df_filt['pdb_id'].str.upper(),
        "source": df_filt['source'],
        "is_protein": (df_filt['protein_or_dna'] == 'protein'),
        "y": y_filt
    })
    meta_full_pool = pd.concat([meta_train, meta_filt], ignore_index=True)

    print(f"Permissible Benchmark-Free Retrieval Pool: {len(y_full_pool)} mutations across {meta_full_pool['pdb_id'].nunique()} PDBs")

    # 2. Strict Benchmark Check
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    bench_pdbs = set(df_bench['pdb_id'].str.upper().unique())
    pool_pdbs = set(meta_full_pool['pdb_id'].unique())
    leak = bench_pdbs.intersection(pool_pdbs)
    print(f"Benchmark PDBs in retrieval pool: {len(leak)}")
    assert len(leak) == 0, f"Critical retrieval index leakage: {leak}"

    # 3. Global Benchmark Retriever (For evaluating 976 benchmark)
    global_retriever = AnalogRetriever(X_full_pool, y_full_pool, meta_full_pool)

    # 4. Fold-Isolated Retrievers for 5-Fold GroupKFold OOF evaluation on 850
    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values
    fold_retrievers = {}

    print("\nBuilding 5-Fold PDB-Isolated Retrievers for Train Set OOF:")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(df_train, groups=groups)):
        train_pdbs = set(df_train.iloc[train_idx]['pdb_id'].str.upper().unique())
        val_pdbs = set(df_train.iloc[val_idx]['pdb_id'].str.upper().unique())
        overlap = train_pdbs.intersection(val_pdbs)
        assert len(overlap) == 0, f"Fold {fold} PDB leak: {overlap}"

        # Strict fold isolation: filter out val_pdbs from both train and filtered pretrain pool
        mask_filt = ~df_filt['pdb_id'].str.upper().isin(val_pdbs).values
        X_filt_isolated = X_filt_all[mask_filt]
        y_filt_isolated = y_filt[mask_filt]
        meta_filt_isolated = meta_filt.iloc[mask_filt].copy()

        X_fold_train = np.vstack([X_train_all[train_idx], X_filt_isolated])
        y_fold_train = np.concatenate([y_train[train_idx], y_filt_isolated])
        meta_fold_train = pd.concat([meta_train.iloc[train_idx], meta_filt_isolated], ignore_index=True)

        overlap_check = set(meta_fold_train['pdb_id'].str.upper()).intersection(val_pdbs)
        assert len(overlap_check) == 0, f"Fold {fold} PDB leak detected: {overlap_check}"

        fold_retrievers[fold] = AnalogRetriever(X_fold_train, y_fold_train, meta_fold_train)
        print(f"  Fold {fold}: Index size = {len(y_fold_train)} mutations (Val PDBs = {len(val_pdbs)}, Train PDBs = {meta_fold_train['pdb_id'].nunique()}, Shared = 0)")

    # Save artifact
    index_path = "models/stage18/analog_indices.pkl"
    with open(index_path, 'wb') as f:
        pickle.dump({
            "global_retriever": global_retriever,
            "fold_retrievers": fold_retrievers,
            "pool_samples": len(y_full_pool),
            "feature_dim": X_full_pool.shape[1],
            "metrics": ["euclidean", "cosine", "mahalanobis", "mechanism_weighted"]
        }, f)

    summary = {
        "retrieval_pool_samples": len(y_full_pool),
        "feature_dim": int(X_full_pool.shape[1]),
        "unique_pdbs_in_pool": int(meta_full_pool['pdb_id'].nunique()),
        "benchmark_pdb_leakage": len(leak),
        "n_folds": 5,
        "fold_index_sizes": {f"fold_{f}": len(r.y_pool) for f, r in fold_retrievers.items()},
        "metrics_supported": ["euclidean", "cosine", "mahalanobis", "mechanism_weighted"]
    }

    with open("results/stage18/analog_index_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved analog retriever indices to {index_path} and summary to results/stage18/analog_index_summary.json")
    print("=" * 80)


if __name__ == '__main__':
    main()
