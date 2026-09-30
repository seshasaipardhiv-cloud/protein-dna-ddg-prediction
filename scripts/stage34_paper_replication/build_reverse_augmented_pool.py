"""
Stage 34 — Step 03: Build Reverse-Augmented Training Pools
==========================================================
Generates mmCSM-NA inspired reverse mutations with strict fold isolation:
1. Splits original observations into 5 GroupKFold folds first.
2. Applies reverse augmentation (y_rev = -y_orig) strictly within training folds.
3. Guarantees that validation folds NEVER contain reverse twins of training mutations.
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage34 import augment_features_reverse, verify_fold_isolation


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 03: BUILD REVERSE-AUGMENTED TRAINING POOLS")
    print("=" * 80)

    os.makedirs("data/stage34/augmented_folds", exist_ok=True)

    df_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    folds = df_train['fold'].values

    print(f"  ✓ Original training observations: N={len(df_train)} across 5 folds")

    for f in range(5):
        val_mask = (folds == f)
        tr_mask = ~val_mask

        df_tr_fold = df_train[tr_mask].copy().reset_index(drop=True)
        df_val_fold = df_train[val_mask].copy().reset_index(drop=True)

        y_tr = df_tr_fold['target'].values

        # Reverse augment training fold only
        # Swap wild_type and mutant, negate target
        df_tr_rev = df_tr_fold.copy()
        df_tr_rev['target'] = -df_tr_fold['target'].values
        wt_tmp = df_tr_rev['wild_type'].copy()
        df_tr_rev['wild_type'] = df_tr_rev['mutant']
        df_tr_rev['mutant'] = wt_tmp
        df_tr_rev['is_augmented'] = True
        df_tr_rev['parent_id'] = np.arange(len(df_tr_fold))

        df_tr_orig = df_tr_fold.copy()
        df_tr_orig['is_augmented'] = False
        df_tr_orig['parent_id'] = np.arange(len(df_tr_fold))

        df_tr_combined = pd.concat([df_tr_orig, df_tr_rev], ignore_index=True)

        # Verify zero leakage into validation fold
        val_pdbs = set(df_val_fold['pdb_id'].str.upper())
        tr_pdbs = set(df_tr_combined['pdb_id'].str.upper())
        overlap = val_pdbs.intersection(tr_pdbs)
        assert len(overlap) == 0, f"Fold {f} has PDB leakage: {overlap}"

        df_tr_combined.to_parquet(f"data/stage34/augmented_folds/train_fold{f}_augmented.parquet", index=False)
        df_val_fold.to_parquet(f"data/stage34/augmented_folds/val_fold{f}_original.parquet", index=False)

        print(f"  Fold {f}: Train orig={len(df_tr_fold)}, Train aug={len(df_tr_combined)}, Val orig={len(df_val_fold)} (0 PDB overlap)")

    print("\nStep 03 completed successfully.\n")


if __name__ == "__main__":
    main()
