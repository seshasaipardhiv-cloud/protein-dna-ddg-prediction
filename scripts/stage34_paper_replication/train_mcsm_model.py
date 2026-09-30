"""
Stage 34 — Step 07: Train & Evaluate mmCSM-NA Model & Reverse Augmentation
==========================================================================
Trains the mmCSM-NA model on graph signatures and dynamics:
1. Compares original-only training vs original + reverse mutations.
2. Enforces strict fold isolation during reverse augmentation.
3. Evaluates 5-fold PDB GroupKFold CV.
4. Generates benchmark predictions.
Saves:
- data/stage34/mcsm_oof_and_bench_preds.npz
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import MCSMNAModel, augment_features_reverse, compute_metrics


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 07: TRAIN & EVALUATE mmCSM-NA MODEL")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)

    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/mcsm_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values
    groups_train = meta_train['pdb_id'].values

    # 2. 5-Fold GroupKFold Cross-Validation: Original Only
    print("\n[Evaluating mmCSM-NA with Original Training Rows Only]")
    gkf = GroupKFold(n_splits=5)
    oof_orig = np.zeros(len(y_train), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, groups=groups_train)):
        model_orig = MCSMNAModel(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        model_orig.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_orig[val_idx] = model_orig.predict(X_train.iloc[val_idx])

    m_orig = compute_metrics(y_train, oof_orig, sst=np.sum((y_train - np.mean(y_train))**2))
    print(f"  mmCSM-NA (Original Only): Pearson r = {m_orig['r']:.4f}, MAE = {m_orig['mae']:.4f}, R² = {m_orig['r2']:.4f}")

    # 3. 5-Fold GroupKFold Cross-Validation: With Reverse Augmentation
    print("\n[Evaluating mmCSM-NA with In-Fold Reverse Mutation Augmentation]")
    oof_aug = np.zeros(len(y_train), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, groups=groups_train)):
        X_tr_fold = X_train.iloc[tr_idx].reset_index(drop=True)
        y_tr_fold = y_train[tr_idx]

        # Reverse augment inside training fold only
        X_tr_aug, y_tr_aug, _ = augment_features_reverse(X_tr_fold, y_tr_fold)

        model_aug = MCSMNAModel(n_estimators=120, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        model_aug.fit(X_tr_aug, y_tr_aug)
        oof_aug[val_idx] = model_aug.predict(X_train.iloc[val_idx])

    m_aug = compute_metrics(y_train, oof_aug, sst=np.sum((y_train - np.mean(y_train))**2))
    print(f"  mmCSM-NA (Reverse Augmented): Pearson r = {m_aug['r']:.4f}, MAE = {m_aug['mae']:.4f}, R² = {m_aug['r2']:.4f}")

    # 4. Full Model Benchmark Predictions
    print("\nTraining full mmCSM-NA model on all training data & predicting benchmark...")
    # Full augmented training
    X_full_aug, y_full_aug, _ = augment_features_reverse(X_train, y_train)
    full_mcsm = MCSMNAModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    full_mcsm.fit(X_full_aug, y_full_aug)
    bench_preds_mcsm = full_mcsm.predict(X_bench)

    np.savez_compressed(
        "data/stage34/mcsm_oof_and_bench_preds.npz",
        oof_orig=oof_orig,
        oof_aug=oof_aug,
        bench_preds=bench_preds_mcsm,
    )

    print("\nStep 07 completed successfully.\n")


if __name__ == "__main__":
    main()
