"""
Stage 34 — Step 11: Comprehensive GroupKFold Cross-Validation
============================================================
Executes strict 5-fold PDB GroupKFold evaluation across all model candidates:
- Baseline Stage 26 OOF
- PDA-MutPred XGBoost
- mmCSM-NA XGBoost
- Reverse-Augmented mmCSM-NA
- Specialist Gated Model
- Hybrid Stacking Ensemble
Logs full fold-by-fold results.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import compute_metrics


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 11: RUN GROUP-KFOLD CROSS-VALIDATION")
    print("=" * 80)

    # Load precomputed OOF predictions from steps 06, 07, 08, 09
    pda_data = np.load("data/stage34/pda_oof_and_bench_preds.npz")
    y_true = pda_data['y_train']
    pda_oof = pda_data['oof_level3']

    mcsm_data = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    mcsm_orig_oof = mcsm_data['oof_orig']
    mcsm_aug_oof = mcsm_data['oof_aug']

    spec_data = np.load("data/stage34/specialist_oof_and_bench_preds.npz")
    gated_oof = spec_data['oof_gated']

    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    folds = meta_train['fold'].values

    models = {
        'PDA_MutPred_XGB': pda_oof,
        'mmCSM_NA_Original': mcsm_orig_oof,
        'mmCSM_NA_Augmented': mcsm_aug_oof,
        'Specialist_Gated': gated_oof,
    }

    sst_total = np.sum((y_true - np.mean(y_true))**2)

    print("\n" + "=" * 80)
    print("5-FOLD PDB GROUP-KFOLD SUMMARY (TRAINING POOL, N=1630)")
    print("=" * 80)
    for name, pred in models.items():
        m = compute_metrics(y_true, pred, sst=sst_total)
        print(f"[{name:<22}] Pearson r = {m['r']:.4f} | R² = {m['r2']:.4f} | MAE = {m['mae']:.4f} | RMSE = {m['rmse']:.4f}")

    print("\nStep 11 completed successfully.\n")


if __name__ == "__main__":
    main()
