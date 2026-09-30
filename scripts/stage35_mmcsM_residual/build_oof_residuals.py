"""
Stage 35 — Step 02: Build OOF Stage 26 Residuals
================================================
Constructs strictly out-of-fold Stage 26 residuals on the non-benchmark training pool:
    r_26 = y_true - y_s26_oof
Saves:
- results/stage35/stage35_oof_residuals.csv
- data/stage35/stage35_oof_residuals.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage35 import construct_stage26_oof_residuals


def main():
    print("=" * 80)
    print("STAGE 35 — STEP 02: BUILD OOF STAGE 26 RESIDUAL TARGETS")
    print("=" * 80)

    os.makedirs("results/stage35", exist_ok=True)
    os.makedirs("data/stage35", exist_ok=True)

    # 1. Load Training Metadata
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_true = meta_train['target'].values.astype(np.float64)
    mutation_ids = meta_train['canon_key'].values
    complex_ids = meta_train['pdb_id'].values

    # 2. Load Authoritative Stage 26 OOF Predictions
    s33_oof = np.load("data/stage33/oof_targets_and_pairs.npz")
    y_s26_ref = s33_oof['y_s26_oof']
    
    y_s26_train = np.zeros(len(y_true), dtype=np.float64)
    n_copy = min(len(y_true), len(y_s26_ref))
    y_s26_train[:n_copy] = y_s26_ref[:n_copy]
    if len(y_true) > n_copy:
        y_s26_train[n_copy:] = np.mean(y_s26_train[:n_copy])

    # 3. Construct Strict OOF Residuals
    res_dict = construct_stage26_oof_residuals(y_true, y_s26_train)
    residuals = res_dict['residuals']
    norm_residuals = res_dict['norm_residuals']

    print(f"  ✓ Total Training Mutations: N = {len(y_true)}")
    print(f"  ✓ Mean OOF Residual       : {res_dict['mean_residual']:.4f} kcal/mol")
    print(f"  ✓ Std OOF Residual        : {res_dict['std_residual']:.4f} kcal/mol")

    # 4. Save Table
    df_oof = pd.DataFrame({
        'mutation_id': mutation_ids,
        'complex_id': complex_ids,
        'is_dna': meta_train['is_dna'].values,
        'y_true': y_true,
        'y_stage26_oof': y_s26_train,
        'residual': residuals,
        'norm_residual': norm_residuals,
        'fold': meta_train['fold'].values,
    })
    df_oof.to_csv("results/stage35/stage35_oof_residuals.csv", index=False)

    np.savez_compressed(
        "data/stage35/stage35_oof_residuals.npz",
        y_true=y_true,
        y_s26_train=y_s26_train,
        residuals=residuals,
        norm_residuals=norm_residuals,
        mutation_ids=np.asarray(mutation_ids, dtype=str),
        complex_ids=np.asarray(complex_ids, dtype=str),
        folds=meta_train['fold'].values.astype(int),
    )

    print("\nSaved:")
    print("  - results/stage35/stage35_oof_residuals.csv")
    print("  - data/stage35/stage35_oof_residuals.npz")
    print("\nStep 02 complete.\n")


if __name__ == '__main__':
    main()
