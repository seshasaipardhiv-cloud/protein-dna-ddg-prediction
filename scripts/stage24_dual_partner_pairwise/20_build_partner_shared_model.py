"""
Stage 24 - Step 20: Build Partner Shared Model (Model B)
========================================================
Builds Model B: Shared Pairwise Architecture with Shared Global Alpha.
Applies single shared alpha across all mutations.
Saves to data/stage24/model_B_shared.npz.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 20: BUILD PARTNER SHARED MODEL (MODEL B)")
    print("=" * 80)

    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        alpha_info = json.load(fp)

    alpha_shared = alpha_info['pooling']['complete_pooling']['alpha_protein']
    print(f"Model B Shared Alpha: {alpha_shared:.6f}")

    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    p_bm = data_prot['p_bm']
    y_champ_bm = data_prot['y_champ_bm']

    y_pred_bm_B = y_champ_bm + alpha_shared * p_bm

    np.savez_compressed(
        "data/stage24/model_B_shared.npz",
        alpha_shared=alpha_shared,
        y_pred_bm=y_pred_bm_B
    )

    print("Model B saved to data/stage24/model_B_shared.npz")
    print("=" * 80)

if __name__ == "__main__":
    main()
