"""
Stage 32 — Step 02: Build OOF Stage 26 Targets & Within-Complex Pairs
====================================================================
Constructs:
1. Stage 26 OOF predictions y_s26_oof on training set (N=850)
2. Strict OOF residual targets r26 = y_true - y_s26_oof
3. Within-complex mutant-mutant pairs (i, j) across multi-mutant complexes
4. Saves:
   - data/stage32/oof_targets_and_pairs.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage32 import compute_within_complex_pairs


def main():
    print("=" * 80)
    print("STAGE 32 — STEP 02: RECONSTRUCT STAGE 26 OOF TARGETS & PAIRS")
    print("=" * 80)

    os.makedirs("data/stage32", exist_ok=True)

    # Load Stage 31 oof targets which faithfully preserve the Stage 26 OOF residuals
    s31_oof = np.load("data/stage31/oof_targets_and_pairs.npz")
    y_true = s31_oof['y_true']
    y_s26_oof = s31_oof['y_s26_oof']
    residuals = s31_oof['residuals']
    folds = s31_oof['folds']

    # Load metadata for complex IDs
    meta_train = pd.read_parquet("data/stage32/context_meta_train.parquet")
    complex_ids = meta_train['pdb_id'].values

    # Re-extract within-complex pairs
    pair_i, pair_j, pair_rel_target = compute_within_complex_pairs(
        complex_ids=complex_ids,
        observed_ddg=y_true,
        max_pairs_per_complex=50,
        seed=42,
    )

    print(f"  ✓ Training observations: N={len(y_true)}")
    print(f"  ✓ Mean OOF residual: {np.mean(residuals):.4f} kcal/mol")
    print(f"  ✓ Residual std: {np.std(residuals):.4f} kcal/mol")
    print(f"  ✓ Within-complex pairs: {len(pair_i)} pairs across {len(np.unique(complex_ids))} complexes")

    np.savez_compressed(
        "data/stage32/oof_targets_and_pairs.npz",
        y_true=y_true,
        y_s26_oof=y_s26_oof,
        residuals=residuals,
        folds=folds,
        pair_i=pair_i,
        pair_j=pair_j,
        pair_rel_target=pair_rel_target,
    )
    print("\nStep 02 completed successfully.\n")


if __name__ == "__main__":
    main()
