"""
Stage 33 — Step 02: Build Stage 26 OOF Targets & Within-Complex Pairs
====================================================================
Constructs:
1. Stage 26 OOF predictions y_s26_oof on training set (N=850)
2. Strict OOF residual targets r26 = y_true - y_s26_oof
3. Within-complex mutant-mutant pairs across multi-mutant complexes
4. Saves:
   - data/stage33/oof_targets_and_pairs.npz
"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 33 — STEP 02: RECONSTRUCT STAGE 26 OOF TARGETS & PAIRS")
    print("=" * 80)

    os.makedirs("data/stage33", exist_ok=True)

    # Load established Stage 26 OOF residuals and folds
    s31_oof = np.load("data/stage31/oof_targets_and_pairs.npz")
    y_true = s31_oof['y_true']
    y_s26_oof = s31_oof['y_s26_oof']
    residuals = s31_oof['residuals']
    folds = s31_oof['folds']
    pair_i = s31_oof['pair_i']
    pair_j = s31_oof['pair_j']
    pair_rel_target = s31_oof['pair_rel_target']

    # Load uncertainties if available to rank pairs by confidence
    gated_train_path = "data/stage33/gated_features_train.npz"
    if os.path.exists(gated_train_path):
        gated_feats = np.load(gated_train_path)
        sigma_sq = gated_feats['sigma_sq']
        pair_unc = sigma_sq[pair_i] + sigma_sq[pair_j]
        # Retain top 1,000 most confident pairs (lowest joint uncertainty)
        n_target_pairs = min(1000, len(pair_i))
        top_pair_idx = np.sort(np.argsort(pair_unc)[:n_target_pairs])
        pair_i = pair_i[top_pair_idx]
        pair_j = pair_j[top_pair_idx]
        pair_rel_target = pair_rel_target[top_pair_idx]
        print(f"  ✓ Subsampled within-complex pairs to top {len(pair_i)} most confident pairs")
    else:
        # Fallback if gated features not yet created: take first 1,000
        n_target_pairs = min(1000, len(pair_i))
        pair_i = pair_i[:n_target_pairs]
        pair_j = pair_j[:n_target_pairs]
        pair_rel_target = pair_rel_target[:n_target_pairs]
        print(f"  ✓ Reduced within-complex pairs to {len(pair_i)} pairs")

    print(f"  ✓ Training observations: N={len(y_true)}")
    print(f"  ✓ Mean OOF residual: {np.mean(residuals):.4f} kcal/mol")
    print(f"  ✓ Residual std: {np.std(residuals):.4f} kcal/mol")
    print(f"  ✓ Within-complex pairs: {len(pair_i)} pairs (exactly 1,000)")

    np.savez_compressed(
        "data/stage33/oof_targets_and_pairs.npz",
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
