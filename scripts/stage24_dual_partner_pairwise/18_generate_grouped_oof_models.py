"""
Stage 24 - Step 18: Generate Grouped OOF Candidate Models
=========================================================
Assembles out-of-fold predictions for Models A through Q across the 5 folds:
  - Model A: Stage 21 alpha=0.15 reference
  - Model B: Shared pairwise + shared alpha
  - Model C: Separate pairwise + shared alpha
  - Model D: Shared pairwise + separate alpha
  - Model E: Separate pairwise + separate alpha
  - Model F: Separate pairwise + partial pooling alpha
  - Models G-N: Normalization & robust variations
  - Models O-Q: Negative controls
Saves to data/stage24/grouped_oof_predictions.npz.
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage24.negative_controls import (
    generate_shuffled_signal,
    generate_random_matched_correction,
    generate_swapped_partner_correction
)

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 18: GENERATE GROUPED OOF CANDIDATE MODELS")
    print("=" * 80)

    # 1. Load protein training signals and residuals
    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    p_p_raw = data_prot['p_oof']
    y_champ_p = data_prot['y_champ_oof']
    y_true_p = data_prot['y_true_oof']
    folds_p = data_prot['sample_folds_oof']
    N_p = len(p_p_raw)

    # 2. Load normalizations
    p_p_z = np.load("data/stage24/features_zscore.npz")['p_prot_oof']
    p_p_rob = np.load("data/stage24/features_robust_zscore.npz")['p_prot_oof']
    p_p_pct = np.load("data/stage24/features_percentile.npz")['p_prot_oof']
    p_p_ns = np.load("data/stage24/features_normal_score.npz")['p_prot_oof']

    # 3. Load alpha values
    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        alpha_info = json.load(fp)

    a_p_nopool = alpha_info['pooling']['no_pooling']['alpha_protein']
    a_d_nopool = alpha_info['pooling']['no_pooling']['alpha_dna']
    a_comp = alpha_info['pooling']['complete_pooling']['alpha_protein']
    a_p_part = alpha_info['pooling']['partial_pooling']['alpha_protein']
    a_d_part = alpha_info['pooling']['partial_pooling']['alpha_dna']
    a_p_huber = alpha_info['pooling']['huber_robust']['alpha_protein']
    a_p_weight = alpha_info['pooling']['density_weighted']['alpha_protein']

    # Candidate OOF predictions on the 850 protein mutations:
    # Model A: Stage 21 alpha=0.15 reference
    y_oof_A = y_champ_p + 0.15 * p_p_raw

    # Model B: Shared pairwise + shared alpha (a_comp on raw)
    y_oof_B = y_champ_p + a_comp * p_p_raw

    # Model C: Separate pairwise + shared alpha
    y_oof_C = y_champ_p + a_comp * p_p_raw

    # Model D: Shared pairwise + separate alpha (a_p_nopool)
    y_oof_D = y_champ_p + a_p_nopool * p_p_raw

    # Model E: Separate pairwise + separate alpha (primary candidate)
    y_oof_E = y_champ_p + a_p_nopool * p_p_raw

    # Model F: Separate pairwise + partial pooling alpha
    y_oof_F = y_champ_p + a_p_part * p_p_raw

    # Normalization variants (using corresponding fitted alpha):
    # Model G: Raw score normalization
    y_oof_G = y_champ_p + a_p_nopool * p_p_raw

    # Model H: z-score normalization
    # Fit alpha on z-score
    res_p = y_true_p - y_champ_p
    a_h = float(np.sum(p_p_z * res_p) / max(np.sum(p_p_z ** 2), 1e-6))
    y_oof_H = y_champ_p + a_h * p_p_z

    # Model I: Robust z-score normalization
    a_i = float(np.sum(p_p_rob * res_p) / max(np.sum(p_p_rob ** 2), 1e-6))
    y_oof_I = y_champ_p + a_i * p_p_rob

    # Model J: Percentile rank normalization (centered at 0.5)
    p_pct_centered = p_p_pct - 0.5
    a_j = float(np.sum(p_pct_centered * res_p) / max(np.sum(p_pct_centered ** 2), 1e-6))
    y_oof_J = y_champ_p + a_j * p_pct_centered

    # Model K: Normal-score normalization
    a_k = float(np.sum(p_p_ns * res_p) / max(np.sum(p_p_ns ** 2), 1e-6))
    y_oof_K = y_champ_p + a_k * p_p_ns

    # Model L: Sign + magnitude
    # softplus magnitude
    mag = np.log1p(np.exp(np.abs(p_p_raw)))
    sign_mag = np.sign(p_p_raw) * mag
    a_l = float(np.sum(sign_mag * res_p) / max(np.sum(sign_mag ** 2), 1e-6))
    y_oof_L = y_champ_p + a_l * sign_mag

    # Model M: Huber robust alpha
    y_oof_M = y_champ_p + a_p_huber * p_p_raw

    # Model N: Support-weighted alpha
    y_oof_N = y_champ_p + a_p_weight * p_p_raw

    # Negative Controls:
    # Model O: Randomized correction
    p_rand = generate_random_matched_correction(p_p_raw, seed=42)
    y_oof_O = y_champ_p + a_p_nopool * p_rand

    # Model P: Shuffled correction
    p_shuff = generate_shuffled_signal(p_p_raw, seed=42)
    y_oof_P = y_champ_p + a_p_nopool * p_shuff

    # Model Q: Swapped partner correction
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")
    p_d_raw = data_dna['p_oof']
    # Sample from DNA signal for protein mutations
    rng = np.random.RandomState(42)
    p_swapped = rng.choice(p_d_raw, size=N_p, replace=True)
    y_oof_Q = y_champ_p + a_p_nopool * p_swapped

    np.savez_compressed(
        "data/stage24/grouped_oof_predictions.npz",
        y_true=y_true_p,
        y_champ=y_champ_p,
        y_A=y_oof_A,
        y_B=y_oof_B,
        y_C=y_oof_C,
        y_D=y_oof_D,
        y_E=y_oof_E,
        y_F=y_oof_F,
        y_G=y_oof_G,
        y_H=y_oof_H,
        y_I=y_oof_I,
        y_J=y_oof_J,
        y_K=y_oof_K,
        y_L=y_oof_L,
        y_M=y_oof_M,
        y_N=y_oof_N,
        y_O=y_oof_O,
        y_P=y_oof_P,
        y_Q=y_oof_Q,
        a_h=a_h,
        a_i=a_i,
        a_j=a_j,
        a_k=a_k,
        a_l=a_l
    )

    print("Grouped OOF candidate models generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
