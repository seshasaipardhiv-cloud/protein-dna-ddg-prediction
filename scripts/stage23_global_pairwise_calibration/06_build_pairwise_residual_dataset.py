"""
Stage 23 - Step 06: Build Pairwise Residual Dataset
===================================================
Constructs the unified training dataset pairing:
  - y_train (850,)
  - y_champ_oof (850,)
  - residuals r_train (850,)
  - pairwise signal p_train (850,)
  - fold assignments (850,)
  - complex identifiers (850,)
Saves to data/stage23/pairwise_residual_dataset.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 06: BUILD PAIRWISE RESIDUAL DATASET")
    print("=" * 80)

    # 1. Load data
    champ_data = np.load("data/stage23/champion_oof_residuals.npz")
    y_train = champ_data['y_train']
    y_champ_oof = champ_data['y_champ_oof']
    residuals = champ_data['residuals']

    pw_data = np.load("data/stage23/pairwise_oof_corrections.npz")
    p_train = pw_data['p_train']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    folds = df_train['fold'].values.astype(np.int32)
    cpx_col = 'pdb_id' if 'pdb_id' in df_train.columns else 'complex_id'
    complexes = df_train[cpx_col].values.astype(str)

    # 2. Statistics
    r_corr = float(np.corrcoef(p_train, residuals)[0, 1])
    cov_pr = float(np.cov(p_train, residuals)[0, 1])
    var_p = float(np.var(p_train))

    print(f"Unified Pairwise Residual Dataset (N={len(y_train)}):")
    print(f"  Pearson corr(p, r) : {r_corr:.4f}")
    print(f"  Cov(p, r)          : {cov_pr:.6f}")
    print(f"  Var(p)             : {var_p:.6f}")
    print(f"  Folds              : {np.bincount(folds).tolist()}")
    print(f"  Unique Complexes   : {len(np.unique(complexes))}")

    np.savez_compressed(
        "data/stage23/pairwise_residual_dataset.npz",
        y_train=y_train,
        y_champ_oof=y_champ_oof,
        residuals=residuals,
        p_train=p_train,
        folds=folds,
        complexes=complexes
    )

    summary = {
        "n_mutations": len(y_train),
        "n_complexes": int(len(np.unique(complexes))),
        "pearson_p_r": r_corr,
        "cov_p_r": cov_pr,
        "var_p": var_p,
        "fold_counts": np.bincount(folds).tolist()
    }

    with open("results/stage23/stage23_raw_data_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("\nPairwise residual dataset successfully constructed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
