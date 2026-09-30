"""
Stage 35 — Step 07: Leave-One-Complex-Out (LOCO) Cross-Validation
================================================================
Runs Leave-One-Complex-Out cross-validation across complexes in the training set as a diagnostic.
Computes LOCO Pearson r, capital R², SSE, MAE, and RMSE.
Saves:
- data/stage35/stage35_loco_results.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import MMCSMResidualModel, compute_metrics, STAGE26_BASELINE
from src.models.stage34 import augment_features_reverse


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 07: LEAVE-ONE-COMPLEX-OUT (LOCO) EVALUATION")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    oof_res = np.load("data/stage35/stage35_oof_residuals.npz")
    y_true = oof_res['y_true']
    y_s26 = oof_res['y_s26_train']
    groups = meta_train['pdb_id'].values

    # Sample top 30 multi-mutant complexes for LOCO evaluation to balance compute
    unique_groups, counts = np.unique(groups, return_counts=True)
    sorted_groups = unique_groups[np.argsort(counts)[::-1]][:30]
    mask_sample = np.isin(groups, sorted_groups)

    X_sub = X_train[mask_sample].reset_index(drop=True)
    y_sub = y_true[mask_sample]
    y_s26_sub = y_s26[mask_sample]
    groups_sub = groups[mask_sample]

    logo = LeaveOneGroupOut()
    loco_preds = np.zeros(len(y_sub), dtype=np.float32)

    print(f"Running LOCO across {len(sorted_groups)} multi-mutant complexes (N={len(y_sub)} mutations)...")
    for tr_idx, val_idx in logo.split(X_sub, groups=groups_sub):
        X_tr = X_sub.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_sub[tr_idx]
        X_aug, y_aug, _ = augment_features_reverse(X_tr, y_tr)

        model = MMCSMResidualModel(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
        model.fit(X_aug, y_aug)
        loco_preds[val_idx] = model.predict(X_sub.iloc[val_idx])

    c_loco = loco_preds - np.mean(loco_preds)
    p_loco_005 = y_s26_sub + 0.05 * c_loco
    sst_sub = float(np.sum((y_sub - np.mean(y_sub)) ** 2))

    m_s26_sub = compute_metrics(y_sub, y_s26_sub, sst_sub)
    m_loco_mcsm = compute_metrics(y_sub, loco_preds, sst_sub)
    m_loco_005 = compute_metrics(y_sub, p_loco_005, sst_sub)

    print("\nLOCO Diagnostic Summary:")
    print(f"  Stage 26 Baseline : SSE = {m_s26_sub['sse']:.4f}, R² = {m_s26_sub['r2']:.4f}, r = {m_s26_sub['r']:.4f}")
    print(f"  mmCSM Standalone  : SSE = {m_loco_mcsm['sse']:.4f}, R² = {m_loco_mcsm['r2']:.4f}, r = {m_loco_mcsm['r']:.4f}")
    print(f"  Stage 26 + 0.05*mm: SSE = {m_loco_005['sse']:.4f}, R² = {m_loco_005['r2']:.4f}, r = {m_loco_005['r']:.4f}")

    out = {
        'n_complexes': len(sorted_groups),
        'n_mutations': len(y_sub),
        'stage26_metrics': m_s26_sub,
        'mmcsm_standalone_metrics': m_loco_mcsm,
        'stage35_loco_metrics': m_loco_005,
    }
    with open("data/stage35/stage35_loco_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nSaved: data/stage35/stage35_loco_results.json")
    print("\nStep 07 complete.\n")


if __name__ == '__main__':
    main()
