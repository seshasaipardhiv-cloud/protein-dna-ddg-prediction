"""
Stage 35 — Step 06: 5-Fold PDB GroupKFold Cross-Validation
==========================================================
Evaluates the mmCSM residual correction under strict 5-fold PDB GroupKFold cross-validation.
All preprocessing, scaling, and reverse augmentation occur strictly inside training folds.
Saves:
- data/stage35/stage35_group_cv_results.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import MMCSMResidualModel, compute_metrics, STAGE26_BASELINE
from src.models.stage34 import augment_features_reverse


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 06: 5-FOLD PDB GROUPKFOLD CROSS-VALIDATION")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    X_train = pd.read_parquet("data/stage34/mcsm_features_train.parquet")
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    oof_res = np.load("data/stage35/stage35_oof_residuals.npz")
    y_true = oof_res['y_true']
    y_s26 = oof_res['y_s26_train']
    groups = meta_train['pdb_id'].values

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y_true), dtype=np.float32)
    fold_metrics = []

    for fold, (tr_idx, val_idx) in enumerate(gkf.split(X_train, groups=groups)):
        X_tr = X_train.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_true[tr_idx]
        X_tr_aug, y_tr_aug, _ = augment_features_reverse(X_tr, y_tr)

        model = MMCSMResidualModel(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42 + fold)
        model.fit(X_tr_aug, y_tr_aug)
        pred_val = model.predict(X_train.iloc[val_idx])
        oof_preds[val_idx] = pred_val

        p_f = y_s26[val_idx] + 0.05 * (pred_val - np.mean(pred_val))
        sst_f = float(np.sum((y_true[val_idx] - np.mean(y_true[val_idx])) ** 2))
        m_f = compute_metrics(y_true[val_idx], p_f, sst_f)
        fold_metrics.append({'fold': fold, 'n': len(val_idx), **m_f})
        print(f"  Fold {fold}: n={len(val_idx):3d} | SSE={m_f['sse']:.4f} | R²={m_f['r2']:.4f} | r={m_f['r']:.4f}")

    # Overall OOF
    c_oof = oof_preds - np.mean(oof_preds)
    p_oof_005 = y_s26 + 0.05 * c_oof
    sst_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    m_oof = compute_metrics(y_true, p_oof_005, sst_tot)

    print("\nOverall 5-Fold GroupKFold OOF:")
    print(f"  Stage 26 + 0.05*mmCSM : SSE = {m_oof['sse']:.4f}, R² = {m_oof['r2']:.6f}, r = {m_oof['r']:.4f}")

    out = {
        'overall_oof': m_oof,
        'fold_metrics': fold_metrics,
    }
    with open("data/stage35/stage35_group_cv_results.json", "w") as f:
        json.dump(out, f, indent=2)

    print("\nSaved: data/stage35/stage35_group_cv_results.json")
    print("\nStep 06 complete.\n")


if __name__ == '__main__':
    main()
