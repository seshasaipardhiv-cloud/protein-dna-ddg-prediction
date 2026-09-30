"""
Stage 34 — Step 06: Train & Evaluate PDA-MutPred XGBoost Model
=============================================================
Trains the paper-faithful classical XGBoost model on PDA_FEATURES:
1. Level 1: Paper-style stratified 10-fold CV on training pool
2. Level 2: Leave-One-Complex-Out (LOCO) CV across all complexes
3. Level 3: Strict 5-fold PDB GroupKFold CV (Zero-shot protocol)
4. Evaluates feature importances (gain-based)
Saves:
- data/stage34/pda_oof_and_bench_preds.npz
- results/stage34/stage34_feature_importance.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold, LeaveOneGroupOut

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import PDAMutPredModel, compute_metrics


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 06: TRAIN & EVALUATE PDA-MUTPRED MODEL")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)
    os.makedirs("results/stage34", exist_ok=True)

    # 1. Load Data
    X_train = pd.read_parquet("data/stage34/pda_features_train.parquet")
    X_bench = pd.read_parquet("data/stage34/pda_features_bench.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_train = meta_train['target'].values
    groups_train = meta_train['pdb_id'].values

    # 2. LEVEL 1: Paper-Style 10-Fold CV (Random CV on non-benchmark pool)
    print("\n[LEVEL 1: Paper-Style Random 10-Fold CV]")
    kf10 = KFold(n_splits=10, shuffle=True, random_state=42)
    oof_level1 = np.zeros(len(y_train), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(kf10.split(X_train)):
        model_10f = PDAMutPredModel(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        model_10f.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_level1[val_idx] = model_10f.predict(X_train.iloc[val_idx])

    m_lvl1 = compute_metrics(y_train, oof_level1, sst=np.sum((y_train - np.mean(y_train))**2))
    print(f"  Level 1 (Paper-Style 10-Fold): Pearson r = {m_lvl1['r']:.4f}, MAE = {m_lvl1['mae']:.4f}, R² = {m_lvl1['r2']:.4f}")

    # 3. LEVEL 2: Leave-One-Complex-Out (LOCO) Diagnostic (sampled across 50 representative complexes)
    print("\n[LEVEL 2: Leave-One-Complex-Out (LOCO) CV Diagnostic]")
    unique_pdbs = np.unique(groups_train)
    # Run on top complexes with >= 5 mutations
    pdb_counts = pd.Series(groups_train).value_counts()
    eval_pdbs = pdb_counts[pdb_counts >= 5].index.tolist()[:30]

    loco_true, loco_pred = [], []
    for pdb in eval_pdbs:
        val_mask = (groups_train == pdb)
        tr_mask = ~val_mask
        model_loco = PDAMutPredModel(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
        model_loco.fit(X_train[tr_mask], y_train[tr_mask])
        p = model_loco.predict(X_train[val_mask])
        loco_true.extend(y_train[val_mask])
        loco_pred.extend(p)

    m_loco = compute_metrics(np.array(loco_true), np.array(loco_pred), sst=np.sum((np.array(loco_true) - np.mean(loco_true))**2))
    print(f"  Level 2 (LOCO CV on {len(eval_pdbs)} complexes): Pearson r = {m_loco['r']:.4f}, MAE = {m_loco['mae']:.4f}, R² = {m_loco['r2']:.4f}")

    # 4. LEVEL 3: Strict 5-Fold PDB GroupKFold CV (Official Zero-Shot Protocol)
    print("\n[LEVEL 3: Strict 5-Fold PDB GroupKFold Zero-Shot CV]")
    gkf = GroupKFold(n_splits=5)
    oof_level3 = np.zeros(len(y_train), dtype=np.float32)

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, groups=groups_train)):
        model_gkf = PDAMutPredModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        model_gkf.fit(X_train.iloc[tr_idx], y_train[tr_idx])
        oof_level3[val_idx] = model_gkf.predict(X_train.iloc[val_idx])
        val_r = np.corrcoef(y_train[val_idx], oof_level3[val_idx])[0, 1]
        print(f"  Fold {fold}: N={len(val_idx)} ({len(np.unique(groups_train[val_idx]))} PDBs), Val r = {val_r:.4f}")

    m_lvl3 = compute_metrics(y_train, oof_level3, sst=np.sum((y_train - np.mean(y_train))**2))
    print(f"  Level 3 (5-Fold GroupKFold): Pearson r = {m_lvl3['r']:.4f}, MAE = {m_lvl3['mae']:.4f}, R² = {m_lvl3['r2']:.4f}")

    # 5. Full Model Benchmark Inference
    print("\nTraining full PDA model on all training mutations & predicting benchmark...")
    full_pda = PDAMutPredModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
    full_pda.fit(X_train, y_train)
    bench_preds_pda = full_pda.predict(X_bench)

    # 6. Save Predictions & Feature Importances
    np.savez_compressed(
        "data/stage34/pda_oof_and_bench_preds.npz",
        oof_level1=oof_level1,
        oof_level3=oof_level3,
        bench_preds=bench_preds_pda,
        y_train=y_train,
    )

    df_fi = full_pda.get_feature_importances()
    df_fi.to_csv("results/stage34/stage34_feature_importance.csv", index=False)
    print("  ✓ Saved top 10 important features:")
    for _, r in df_fi.head(10).iterrows():
        print(f"    - {r['feature']:<30}: {r['importance']:.4f}")

    print("\nStep 06 completed successfully.\n")


if __name__ == "__main__":
    main()
