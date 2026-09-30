"""
Stage 24 - Step 24: Generate Benchmark Predictions
===================================================
Applies the frozen candidate models to generate predictions on the
untouched 976-mutation frozen benchmark:
  - Model A: Stage 21 alpha=0.15 reference
  - Model B: Shared pairwise + shared alpha
  - Model C: Separate pairwise + shared alpha
  - Model D: Shared pairwise + separate alpha
  - Model E: Separate pairwise + separate alpha (primary)
  - Model F: Separate pairwise + partial pooling alpha
  - Models G-N: Normalization and robust variations
  - Models O-Q: Negative controls
Saves to data/stage24/benchmark_predictions.npz.
"""

import os
import sys
import json
import numpy as np

def main():
    print("=" * 80)
    print("STAGE 24 - STEP 24: GENERATE BENCHMARK PREDICTIONS")
    print("=" * 80)

    # 1. Load benchmark targets and champion baseline
    data_champ = np.load("data/stage21/benchmark_champion.npz")
    y_champ_bm = data_champ['y_champ']
    y_true_bm = np.load("data/stage21/stage21_final_predictions.npz")['y_true']
    N_bm = len(y_champ_bm)

    # Load Stage 21 champion reference
    data_s23 = np.load("data/stage23/stage23_final_predictions.npz")
    y_s21_champ = data_s23['y_s21_champ']

    # 2. Load benchmark pairwise signals
    data_prot = np.load("data/stage24/protein_pairwise_signal.npz")
    data_dna = np.load("data/stage24/dna_pairwise_signal.npz")
    p_p_raw = data_prot['p_bm']
    p_d_raw = data_dna['p_bm']

    labels = np.load("data/stage24/mutation_type_labels.npz")
    is_prot = labels['is_prot_bench']

    # 3. Load normalizations
    p_p_z = np.load("data/stage24/features_zscore.npz")['p_prot_bm']
    p_p_rob = np.load("data/stage24/features_robust_zscore.npz")['p_prot_bm']
    p_p_pct = np.load("data/stage24/features_percentile.npz")['p_prot_bm']
    p_p_ns = np.load("data/stage24/features_normal_score.npz")['p_prot_bm']

    # 4. Load fitted alphas and coefficients
    with open("data/stage24/hierarchical_alpha_fit.json") as fp:
        alpha_info = json.load(fp)

    a_p_nopool = alpha_info['pooling']['no_pooling']['alpha_protein']
    a_d_nopool = alpha_info['pooling']['no_pooling']['alpha_dna']
    a_comp = alpha_info['pooling']['complete_pooling']['alpha_protein']
    a_p_part = alpha_info['pooling']['partial_pooling']['alpha_protein']
    a_d_part = alpha_info['pooling']['partial_pooling']['alpha_dna']
    a_p_huber = alpha_info['pooling']['huber_robust']['alpha_protein']
    a_p_weight = alpha_info['pooling']['density_weighted']['alpha_protein']

    data_oof = np.load("data/stage24/grouped_oof_predictions.npz")
    a_h = float(data_oof['a_h'])
    a_i = float(data_oof['a_i'])
    a_j = float(data_oof['a_j'])
    a_k = float(data_oof['a_k'])
    a_l = float(data_oof['a_l'])

    # Build benchmark predictions:
    # Model A: Stage 21 alpha=0.15 reference
    y_A = y_s21_champ.copy()

    # Model B: Shared pairwise + shared alpha
    y_B = y_champ_bm + a_comp * p_p_raw

    # Model C: Separate pairwise + shared alpha
    y_C = y_champ_bm + a_comp * p_p_raw

    # Model D: Shared pairwise + separate alpha
    y_D = y_champ_bm + a_p_nopool * p_p_raw

    # Model E: Separate pairwise + separate alpha (primary)
    y_E = y_champ_bm.copy()
    y_E[is_prot] += a_p_nopool * p_p_raw[is_prot]
    y_E[~is_prot] += a_d_nopool * p_d_raw[~is_prot]

    # Model F: Separate pairwise + partial pooling alpha
    y_F = y_champ_bm.copy()
    y_F[is_prot] += a_p_part * p_p_raw[is_prot]
    y_F[~is_prot] += a_d_part * p_d_raw[~is_prot]

    # Diagnostic normalization models (G-K):
    # Model G: Raw score
    y_G = y_champ_bm + a_p_nopool * p_p_raw

    # Model H: z-score
    y_H = y_champ_bm + a_h * p_p_z

    # Model I: Robust z-score
    y_I = y_champ_bm + a_i * p_p_rob

    # Model J: Percentile rank
    p_pct_centered = p_p_pct - 0.5
    y_J = y_champ_bm + a_j * p_pct_centered

    # Model K: Normal-score
    y_K = y_champ_bm + a_k * p_p_ns

    # Model L: Sign + magnitude
    mag = np.log1p(np.exp(np.abs(p_p_raw)))
    sign_mag = np.sign(p_p_raw) * mag
    y_L = y_champ_bm + a_l * sign_mag

    # Model M: Robust Huber
    y_M = y_champ_bm + a_p_huber * p_p_raw

    # Model N: Support-weighted alpha
    y_N = y_champ_bm + a_p_weight * p_p_raw

    # Negative controls (O-Q):
    # Model O: Randomized correction
    rng = np.random.RandomState(42)
    p_rand = rng.normal(np.mean(p_p_raw), max(np.std(p_p_raw), 1e-4), size=N_bm).astype(np.float32)
    y_O = y_champ_bm + a_p_nopool * p_rand

    # Model P: Shuffled correction
    p_shuff = p_p_raw.copy()
    rng.shuffle(p_shuff)
    y_P = y_champ_bm + a_p_nopool * p_shuff

    # Model Q: Swapped-partner correction (applying DNA encoder signal to protein mutations)
    y_Q = y_champ_bm + a_p_nopool * p_d_raw

    np.savez_compressed(
        "data/stage24/benchmark_predictions.npz",
        y_true=y_true_bm,
        y_champ=y_champ_bm,
        y_s21_champ=y_s21_champ,
        y_A=y_A,
        y_B=y_B,
        y_C=y_C,
        y_D=y_D,
        y_E=y_E,
        y_F=y_F,
        y_G=y_G,
        y_H=y_H,
        y_I=y_I,
        y_J=y_J,
        y_K=y_K,
        y_L=y_L,
        y_M=y_M,
        y_N=y_N,
        y_O=y_O,
        y_P=y_P,
        y_Q=y_Q
    )

    print("Benchmark predictions generated for Models A through Q.")
    print("=" * 80)

if __name__ == "__main__":
    main()
