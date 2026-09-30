"""
Stage 36 — Step 03: Build Strict Out-Of-Fold Stage 35 Residuals
===============================================================
Constructs strictly out-of-fold Stage 35 residuals on the training pool (N=1630):
    r35_i = y_true_i - y35_oof_i
where:
    y35_oof_i = y26_oof_i + 0.05 * clip(c_mcsm_oof_i, 1.0)
Never uses in-sample Stage 35 predictions.
Saves:
- results/stage36/stage36_oof_residuals.csv
- data/stage36/stage36_oof_residuals.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 36 — STEP 03: BUILD STRICT STAGE 35 OOF RESIDUAL TARGETS")
    print("=" * 80)
    
    os.makedirs("results/stage36", exist_ok=True)
    os.makedirs("data/stage36", exist_ok=True)
    
    # 1. Load Training Metadata & Targets
    meta_train = pd.read_parquet("data/stage34/training_all_mutations.parquet")
    y_true = meta_train['target'].values.astype(np.float64)
    mutation_ids = meta_train['canon_key'].values
    complex_ids = meta_train['pdb_id'].values
    is_dna = meta_train['is_dna'].values
    folds = meta_train['fold'].values.astype(int)
    
    # 2. Load Stage 26 OOF Predictions
    s35_oof_data = pd.read_csv("results/stage35/stage35_oof_residuals.csv")
    y_s26_oof = s35_oof_data['y_stage26_oof'].values.astype(np.float64)
    
    # 3. Load Stage 35 mmCSM OOF Predictions
    mcsm_npz = np.load("data/stage34/mcsm_oof_and_bench_preds.npz")
    oof_aug = mcsm_npz['oof_aug'].astype(np.float64)
    c_mcsm_oof = oof_aug - np.mean(oof_aug)
    c_mcsm_clipped = np.clip(c_mcsm_oof, -1.0, 1.0)
    
    # Construct strict OOF Stage 35 prediction
    y_s35_oof = y_s26_oof + 0.05 * c_mcsm_clipped
    
    # Target residuals
    r35 = y_true - y_s35_oof
    
    sse_s26 = np.sum((y_true - y_s26_oof) ** 2)
    sse_s35 = np.sum((y_true - y_s35_oof) ** 2)
    delta_sse_train = sse_s35 - sse_s26
    
    print(f"  ✓ Training Mutations N        : {len(y_true)}")
    print(f"  ✓ Training Stage 26 OOF SSE   : {sse_s26:.4f}")
    print(f"  ✓ Training Stage 35 OOF SSE   : {sse_s35:.4f} (ΔSSE: {delta_sse_train:.4f})")
    print(f"  ✓ Target Residual r35 Mean    : {np.mean(r35):.4f} kcal/mol")
    print(f"  ✓ Target Residual r35 Std     : {np.std(r35):.4f} kcal/mol")
    print(f"  ✓ Target Residual r35 Range   : [{np.min(r35):.4f}, {np.max(r35):.4f}]")
    
    # 4. Save Table
    df_oof = pd.DataFrame({
        'mutation_id': mutation_ids,
        'complex_id': complex_ids,
        'is_dna': is_dna,
        'fold': folds,
        'y_true': y_true,
        'y_stage26_oof': y_s26_oof,
        'y_stage35_oof': y_s35_oof,
        'r35_residual': r35,
    })
    df_oof.to_csv("results/stage36/stage36_oof_residuals.csv", index=False)
    
    np.savez_compressed(
        "data/stage36/stage36_oof_residuals.npz",
        y_true=y_true,
        y_s26_oof=y_s26_oof,
        y_s35_oof=y_s35_oof,
        r35=r35,
        mutation_ids=np.asarray(mutation_ids, dtype=str),
        complex_ids=np.asarray(complex_ids, dtype=str),
        folds=folds,
        is_dna=is_dna,
    )
    
    print("\nSaved:")
    print("  - results/stage36/stage36_oof_residuals.csv")
    print("  - data/stage36/stage36_oof_residuals.npz")
    print("Step 03 complete.\n")


if __name__ == '__main__':
    main()
