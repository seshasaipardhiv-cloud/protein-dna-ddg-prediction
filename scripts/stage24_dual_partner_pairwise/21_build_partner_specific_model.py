"""
Stage 24 - Step 21: Build Partner Specific Model (Model E)
==========================================================
Builds Model E: Dedicated Protein & DNA Pairwise with Separate Unpooled Alphas:
  y_hat = y_champ + alpha_P * p_P   (for protein mutations)
  y_hat = y_champ + alpha_D * p_D   (for DNA mutations)
Per Section 18: Partner-specific calibration matrix:
  No cross-routing.
Saves to data/stage24/model_E_partner_specific.npz.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 21: BUILD PARTNER SPECIFIC MODEL (MODEL E)")
    print("=" * 80)

    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        alpha_info = json.load(fp)

    a_p = alpha_info['pooling']['no_pooling']['alpha_protein']
    a_d = alpha_info['pooling']['no_pooling']['alpha_dna']
    print(f"Model E Partner-Specific Alphas: alpha_P={a_p:.6f}, alpha_D={a_d:.6f}")

    labels = np.load("data/stage24/mutation_type_labels.npz")
    is_prot_bm = labels['is_prot_bench']

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")

    p_p_bm = data_prot['p_bm']
    p_d_bm = data_dna['p_bm']
    y_champ_bm = data_prot['y_champ_bm']
    N_bm = len(y_champ_bm)

    y_pred_bm_E = y_champ_bm.copy()
    # Route partner specific corrections
    y_pred_bm_E[is_prot_bm] += a_p * p_p_bm[is_prot_bm]
    y_pred_bm_E[~is_prot_bm] += a_d * p_d_bm[~is_prot_bm]

    np.savez_compressed(
        "data/stage24/model_E_partner_specific.npz",
        alpha_protein=a_p,
        alpha_dna=a_d,
        y_pred_bm=y_pred_bm_E
    )

    print("Model E saved to data/stage24/model_E_partner_specific.npz")
    print("=" * 80)

if __name__ == "__main__":
    main()
