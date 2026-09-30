"""
Stage 24 - Step 22: Build Partial Pooling Model (Model F)
=========================================================
Builds Model F: Dedicated Protein & DNA Pairwise with Hierarchical Partial Pooling:
  y_hat = y_champ + alpha_P_pooled * p_P   (for protein mutations)
  y_hat = y_champ + alpha_D_pooled * p_D   (for DNA mutations)
Saves to data/stage24/model_F_partial_pooling.npz.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 22: BUILD PARTIAL POOLING MODEL (MODEL F)")
    print("=" * 80)

    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        alpha_info = json.load(fp)

    a_p_pooled = alpha_info['pooling']['partial_pooling']['alpha_protein']
    a_d_pooled = alpha_info['pooling']['partial_pooling']['alpha_dna']
    a_g = alpha_info['pooling']['partial_pooling']['alpha_global']
    print(f"Model F Partial-Pooled Alphas: alpha_P={a_p_pooled:.6f}, alpha_D={a_d_pooled:.6f} (global={a_g:.6f})")

    labels = np.load("data/stage24/mutation_type_labels.npz")
    is_prot_bm = labels['is_prot_bench']

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")

    p_p_bm = data_prot['p_bm']
    p_d_bm = data_dna['p_bm']
    y_champ_bm = data_prot['y_champ_bm']
    N_bm = len(y_champ_bm)

    y_pred_bm_F = y_champ_bm.copy()
    y_pred_bm_F[is_prot_bm] += a_p_pooled * p_p_bm[is_prot_bm]
    y_pred_bm_F[~is_prot_bm] += a_d_pooled * p_d_bm[~is_prot_bm]

    np.savez_compressed(
        "data/stage24/model_F_partial_pooling.npz",
        alpha_protein_pooled=a_p_pooled,
        alpha_dna_pooled=a_d_pooled,
        alpha_global=a_g,
        y_pred_bm=y_pred_bm_F
    )

    print("Model F saved to data/stage24/model_F_partial_pooling.npz")
    print("=" * 80)

if __name__ == "__main__":
    main()
