"""
Stage 24 - Step 13: Build Percentile Rank Pairwise Features
===========================================================
Per Section 16 & 17:
  Percentile normalization: rank(p) / (N_tr + 1).
  MUST determine percentile relative to TRAINING mutations only.
  Never computes percentile using the full benchmark population.
Saves to data/stage24/features_percentile.npz.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.rank_normalizer import PairwiseRankNormalizer

def normalize_percentile_foldwise(p_oof, folds, p_bench):
    N_tr = len(p_oof)
    N_bm = len(p_bench)
    p_norm_oof = np.zeros(N_tr, dtype=np.float32)
    p_norm_bm_folds = np.zeros((5, N_bm), dtype=np.float32)

    for f in range(5):
        val_mask = (folds == f)
        train_mask = ~val_mask

        normer = PairwiseRankNormalizer(method='percentile')
        normer.fit(p_oof[train_mask])

        p_norm_oof[val_mask] = normer.transform(p_oof[val_mask])
        p_norm_bm_folds[f] = normer.transform(p_bench)

    p_norm_bm = np.mean(p_norm_bm_folds, axis=0)
    return p_norm_oof, p_norm_bm

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 13: BUILD PERCENTILE RANK PAIRWISE FEATURES")
    print("=" * 80)

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")

    p_prot_oof = data_prot['p_oof']
    p_prot_bm = data_prot['p_bm']
    prot_folds = data_prot['sample_folds_oof']

    p_dna_oof = data_dna['p_oof']
    p_dna_bm = data_dna['p_bm']
    dna_folds = data_dna['sample_folds_oof']

    p_prot_pct_oof, p_prot_pct_bm = normalize_percentile_foldwise(p_prot_oof, prot_folds, p_prot_bm)
    p_dna_pct_oof, p_dna_pct_bm = normalize_percentile_foldwise(p_dna_oof, dna_folds, p_dna_bm)

    print("Percentile rank normalization complete:")
    print(f"  Protein OOF percentile min/max: {np.min(p_prot_pct_oof):.4f} / {np.max(p_prot_pct_oof):.4f}")
    print(f"  DNA OOF percentile min/max    : {np.min(p_dna_pct_oof):.4f} / {np.max(p_dna_pct_oof):.4f}")

    np.savez_compressed(
        "data/stage24/features_percentile.npz",
        p_prot_oof=p_prot_pct_oof,
        p_prot_bm=p_prot_pct_bm,
        p_dna_oof=p_dna_pct_oof,
        p_dna_bm=p_dna_pct_bm
    )

    print("Saved to data/stage24/features_percentile.npz")
    print("=" * 80)

if __name__ == "__main__":
    main()
