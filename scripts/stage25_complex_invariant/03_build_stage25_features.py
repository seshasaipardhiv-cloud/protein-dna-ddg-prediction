"""
Stage 25 - Step 03: Build Unified Feature Datasets
==================================================
Assembles:
  - Base mutation state X (78 dim)
  - Stage 21 pairwise signal p_pw (1 dim)
  - Stage 21 working champion prediction y_s21 (1 dim)
  - Stage 21 residual target r_s21 on training set (1 dim)
  - Secondary representations: Stage 19 graph edits (52 dim), Stage 19 energy features (8 dim)
  - Metadata: pdb_id, fold, mutation_class, canonical_mutation_key
Saves to data/stage25/stage25_features_train.npz and stage25_features_bench.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 03: BUILD UNIFIED FEATURE DATASETS")
    print("=" * 80)

    # 1. Load dataframes
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    # 2. Base mutation states (78 dim)
    X_train = np.load("data/stage21/mutation_state_train.npz")['X'].astype(np.float32)
    X_bench = np.load("data/stage21/mutation_state_bench.npz")['X'].astype(np.float32)

    # 3. Stage 21 pairwise signals & predictions
    pw_train = np.load("data/stage21/pairwise_correction_oof.npz")['r_hat_pairwise'].astype(np.float32)
    champ_oof = np.load("data/stage21/champion_oof_residuals.npz")['y_champ_oof'].astype(np.float32)
    y_train = np.load("data/stage21/champion_oof_residuals.npz")['y_train'].astype(np.float32)

    pw_bench = np.load("data/stage21/benchmark_corrections.npz")['r_hat_pairwise'].astype(np.float32)
    champ_bench = np.load("data/stage21/benchmark_champion.npz")['y_champ'].astype(np.float32)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float32)

    # Working champion predictions: y_s21 = y_champ + 0.15 * p_pw
    y_s21_oof = champ_oof + 0.15 * pw_train
    r_s21_train = y_train - y_s21_oof

    y_s21_bench = champ_bench + 0.15 * pw_bench

    # 4. Secondary representations
    g_train = np.load("data/stage19/graph_edits_train.npz")['X_edits'].astype(np.float32)
    g_bench = np.load("data/stage19/graph_edits_bench.npz")['X_edits'].astype(np.float32)

    e_train = np.load("data/stage19/energy_features_train.npz")['E_feats'].astype(np.float32)
    e_bench = np.load("data/stage19/energy_features_bench.npz")['E_feats'].astype(np.float32)

    # 5. Metadata
    folds_train = df_train['fold'].values.astype(np.int32)
    cpx_train = df_train['pdb_id'].values.astype('U32')
    cpx_bench = df_bench['pdb_id'].values.astype('U32')

    mclass_train = df_train['mutation_class'].values.astype('U32')
    mclass_bench = df_bench['mutation_class'].values.astype('U32')

    keys_train = df_train['canonical_mutation_key'].values.astype('U64')
    keys_bench = df_bench['canonical_mutation_key'].values.astype('U64')

    # Transformation features: WT/MUT props, deltas, magnitudes (columns 0:19 in X)
    X_chem_train = X_train[:, :19]
    X_chem_bench = X_bench[:, :19]

    # Save to data/stage25/
    np.savez_compressed(
        "data/stage25/stage25_features_train.npz",
        X=X_train,
        X_chem=X_chem_train,
        pw_signal=pw_train,
        y_train=y_train,
        y_champ_oof=champ_oof,
        y_s21_oof=y_s21_oof,
        r_s21=r_s21_train,
        graph_edits=g_train,
        energy_feats=e_train,
        folds=folds_train,
        complexes=cpx_train,
        mutation_class=mclass_train,
        keys=keys_train
    )

    np.savez_compressed(
        "data/stage25/stage25_features_bench.npz",
        X=X_bench,
        X_chem=X_chem_bench,
        pw_signal=pw_bench,
        y_true=y_bench,
        y_champ_bench=champ_bench,
        y_s21_bench=y_s21_bench,
        graph_edits=g_bench,
        energy_feats=e_bench,
        complexes=cpx_bench,
        mutation_class=mclass_bench,
        keys=keys_bench
    )

    print(f"  Training features built: X={X_train.shape}, r_s21 mean={np.mean(r_s21_train):.4f}, std={np.std(r_s21_train):.4f}")
    print(f"  Benchmark features built: X={X_bench.shape}, y_s21 SSE={np.sum((y_bench - y_s21_bench)**2):.4f}")
    print("  Artifacts saved to data/stage25/.")
    print("=" * 80)

if __name__ == "__main__":
    main()
