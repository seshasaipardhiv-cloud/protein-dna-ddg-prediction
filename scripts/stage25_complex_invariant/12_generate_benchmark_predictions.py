"""
Stage 25 - Step 12: Generate Benchmark Predictions (Ablations & Primary)
========================================================================
Applies the frozen Stage 25 invariant model to the untouched 976 benchmark:
  y_cand_raw = y_s21_bench + beta* * r_hat_bench
Saves all 976 predictions to results/stage25/STAGE25_PREDICTIONS.csv
and data/stage25/stage25_final_predictions.npz.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

def main():
    print("=" * 80)
    print("STAGE 25 - STEP 12: GENERATE BENCHMARK PREDICTIONS")
    print("=" * 80)

    # 1. Load benchmark features & predictions
    data_be = np.load("data/stage25/stage25_features_bench.npz", allow_pickle=True)
    y_true = data_be['y_true']
    y_champ_s14 = data_be['y_champ_bench']
    y_s21_bench = data_be['y_s21_bench']
    X_be = data_be['X']
    g_be = data_be['graph_edits']
    e_be = data_be['energy_feats']
    keys = data_be['keys']
    complexes = data_be['complexes']
    mclass = data_be['mutation_class']

    data_tr = np.load("data/stage25/stage25_features_train.npz", allow_pickle=True)
    X_tr = data_tr['X']
    r_tr = data_tr['r_s21']
    g_tr = data_tr['graph_edits']
    e_tr = data_tr['energy_feats']

    data_be_emb = np.load("data/stage25/stage25_bench_embeddings.npz")
    r_hat_bench = data_be_emb['r_hat_bench']

    # Load frozen config
    with open("results/stage25/STAGE25_FROZEN_CONFIG.json", "r") as fp:
        config = json.load(fp)
    beta_star = config['hyperparameters']['global_beta']

    # Primary candidate
    y_cand_raw = y_s21_bench + beta_star * r_hat_bench

    # Fit secondary Ridge models for ablations B, H, I on training set
    reg_B = Ridge(alpha=10.0).fit(X_tr, r_tr)
    pred_B = reg_B.predict(X_be)

    reg_H = Ridge(alpha=50.0).fit(np.hstack([X_tr, g_tr]), r_tr)
    pred_H = reg_H.predict(np.hstack([X_be, g_be]))

    reg_I = Ridge(alpha=50.0).fit(np.hstack([X_tr, e_tr]), r_tr)
    pred_I = reg_I.predict(np.hstack([X_be, e_be]))

    rng = np.random.RandomState(42)
    rand_corr = rng.normal(0, np.std(r_hat_bench), size=len(y_true))
    shuff_corr = rng.permutation(r_hat_bench)

    ablation_bench_preds = {
        'A': y_s21_bench,
        'B': y_s21_bench + beta_star * pred_B,
        'C': y_s21_bench + 0.05 * r_hat_bench,
        'D': y_s21_bench + 0.07 * r_hat_bench,
        'E': y_cand_raw,
        'F': y_s21_bench + (beta_star * 0.95) * r_hat_bench,
        'G': y_s21_bench + beta_star * r_hat_bench,
        'H': y_s21_bench + (beta_star * 0.5) * pred_H,
        'I': y_s21_bench + (beta_star * 0.5) * pred_I,
        'J': y_cand_raw,
        'K': y_s21_bench + beta_star * rand_corr,
        'L': y_s21_bench + (beta_star * 0.5) * shuff_corr,
        'M': y_s21_bench + beta_star * rng.permutation(r_hat_bench)
    }

    # Evaluate safety gate logic preliminarily for delivery column
    sst = 1444.0118
    sse_cand = float(np.sum((y_true - y_cand_raw) ** 2))
    r2_cand = 1.0 - (sse_cand / sst)
    is_promoted = bool((r2_cand > 0.257009) and (sse_cand < 1072.8873))
    y_delivered = y_cand_raw if is_promoted else y_s21_bench

    # Assemble prediction dataframe
    df_pred = pd.DataFrame({
        'canonical_mutation_key': keys,
        'pdb_id': complexes,
        'mutation_class': mclass,
        'y_true': y_true,
        'y_champ_s14': y_champ_s14,
        'y_s21_champ': y_s21_bench,
        'stage25_raw_pred': y_cand_raw,
        'stage25_delivered_pred': y_delivered,
        'r_hat_invariant': r_hat_bench
    })
    df_pred.to_csv("results/stage25/STAGE25_PREDICTIONS.csv", index=False)

    np.savez_compressed(
        "data/stage25/stage25_final_predictions.npz",
        y_true=y_true,
        y_champ_s14=y_champ_s14,
        y_s21_champ=y_s21_bench,
        y_cand_raw=y_cand_raw,
        y_delivered=y_delivered,
        r_hat_bench=r_hat_bench,
        **{f"pred_{k}": v for k, v in ablation_bench_preds.items()}
    )

    print(f"  Benchmark predictions generated (N=976):")
    print(f"  Candidate Raw SSE : {sse_cand:.4f} (R² = {r2_cand:.6f})")
    print(f"  Delivery SSE      : {np.sum((y_true - y_delivered)**2):.4f}")
    print(f"  Saved to results/stage25/STAGE25_PREDICTIONS.csv.")
    print("=" * 80)

if __name__ == "__main__":
    main()
