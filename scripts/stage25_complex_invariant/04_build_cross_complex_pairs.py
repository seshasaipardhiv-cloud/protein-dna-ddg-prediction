"""
Stage 25 - Step 04: Build Cross-Complex Mutation Pairs
======================================================
Constructs cross-complex positive and negative triplets:
  - Pairs mutations with matching/similar chemical transformation from DIFFERENT PDBs (positives)
  - Pairs mutations with dissimilar chemical transformations from DIFFERENT PDBs (negatives)
  - Built strictly within training folds (zero validation leakage)
Saves to data/stage25/cross_complex_triplets.npz.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage25.contrastive_loss import build_cross_complex_pairs

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 04: BUILD CROSS-COMPLEX MUTATION PAIRS")
    print("=" * 80)

    data = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    X_chem = data['X_chem']
    complexes = data['complexes']
    folds = data['folds']

    fold_triplets = {}

    for fold_idx in range(5):
        train_mask = (folds != fold_idx)
        train_indices = np.where(train_mask)[0]

        X_chem_fold = X_chem[train_mask]
        cpx_fold = complexes[train_mask]

        anchors_loc, pos_loc, neg_loc = build_cross_complex_pairs(
            X_chem_fold,
            cpx_fold,
            sim_threshold_pos=0.80,
            sim_threshold_neg=0.25,
            max_pairs=3000,
            seed=42 + fold_idx
        )

        # Map back to global indices
        anchors_glob = train_indices[anchors_loc]
        pos_glob = train_indices[pos_loc]
        neg_glob = train_indices[neg_loc]

        fold_triplets[f"fold_{fold_idx}_anchors"] = anchors_glob
        fold_triplets[f"fold_{fold_idx}_positives"] = pos_glob
        fold_triplets[f"fold_{fold_idx}_negatives"] = neg_glob

        print(f"  Fold {fold_idx}: Generated {len(anchors_glob)} cross-complex triplets across {len(np.unique(cpx_fold))} train PDBs.")

    # Also build full training set triplets for final model
    anchors_full, pos_full, neg_full = build_cross_complex_pairs(
        X_chem,
        complexes,
        sim_threshold_pos=0.80,
        sim_threshold_neg=0.25,
        max_pairs=5000,
        seed=100
    )
    fold_triplets["full_anchors"] = anchors_full
    fold_triplets["full_positives"] = pos_full
    fold_triplets["full_negatives"] = neg_full
    print(f"  Full training set: Generated {len(anchors_full)} cross-complex triplets.")

    np.savez_compressed("data/stage25/cross_complex_triplets.npz", **fold_triplets)
    print("  Artifacts saved to data/stage25/cross_complex_triplets.npz.")
    print("=" * 80)

if __name__ == "__main__":
    main()
