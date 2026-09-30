"""
Stage 20 - Step 19: Build Complementarity & Local Error Field Model
===================================================================
Evaluates:
  1. Error correlations between champion and Stage 20 models:
     corr(e_champ, e_relative), corr(e_champ, e_abs), corr(e_champ, e_calib)
  2. Local Error Field test:
     Tests whether neighboring mutation residuals are significantly correlated.
Determines data-driven local error correction policy.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 19: COMPLEMENTARITY & LOCAL ERROR FIELD TEST")
    print("=" * 80)

    # 1. Load targets and OOF predictions
    df_champ_oof = pd.read_parquet("results/stage20/base/stage14_champion_oof.parquet")
    y_true = df_champ_oof['y_true'].values if 'y_true' in df_champ_oof.columns else df_champ_oof['target'].values
    y_champ = df_champ_oof['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_oof.columns else df_champ_oof['y_pred'].values
    e_champ = y_true - y_champ

    data_rel = np.load("data/stage20/relative_predictions.npz")
    data_abs = np.load("data/stage20/absolute_predictions.npz")
    data_calib = np.load("data/stage20/calibration_predictions.npz")
    data_obs = np.load("data/stage20/observation_predictions.npz")
    neigh_tr = np.load("data/stage20/neighborhoods_train.npz")

    e_abs = y_true - data_abs['oof_abs']
    e_calib_g = y_true - data_calib['oof_global']
    e_calib_l = y_true - data_calib['oof_local']
    e_obs = y_true - data_obs['oof_obs']

    # 2. Error correlations
    corr_champ_abs = float(np.corrcoef(e_champ, e_abs)[0, 1])
    corr_champ_calib_g = float(np.corrcoef(e_champ, e_calib_g)[0, 1])
    corr_champ_calib_l = float(np.corrcoef(e_champ, e_calib_l)[0, 1])
    corr_champ_obs = float(np.corrcoef(e_champ, e_obs)[0, 1])

    print("Error Correlation with Champion e_champ:")
    print(f"  Absolute Model e_abs   : {corr_champ_abs:.4f}")
    print(f"  Global Calib e_calib_g : {corr_champ_calib_g:.4f}")
    print(f"  Local Calib e_calib_l  : {corr_champ_calib_l:.4f}")
    print(f"  Observation e_obs      : {corr_champ_obs:.4f}")

    # 3. Local Error Field Test (Section 22)
    # Compare correlation of e_champ[i] with mean e_champ of its top-5 nearest neighbors
    top5_idx = neigh_tr['top5_idx']
    neighbor_errors = np.mean(e_champ[top5_idx], axis=1)

    r_local_err, p_local_err = pearsonr(e_champ, neighbor_errors)

    # Random permutation test
    rng = np.random.RandomState(42)
    random_neighbor_errors = np.mean(e_champ[rng.choice(len(e_champ), size=top5_idx.shape)], axis=1)
    r_rand_err, _ = pearsonr(e_champ, random_neighbor_errors)

    print(f"\nLocal Error Field Diagnostics:")
    print(f"  Corr(e_i, neighbor_e)  : {r_local_err:.4f} (p={p_local_err:.4e})")
    print(f"  Corr(e_i, random_e)    : {r_rand_err:.4f}")

    use_local_error_correction = bool(r_local_err > 0.10 and p_local_err < 0.05)
    print(f"  Decision: {'ENABLE' if use_local_error_correction else 'DISABLE'} local error correction field")

    # 4. Error Covariance Matrix
    E_mat = np.column_stack([e_champ, e_abs, e_calib_l, e_obs])
    cov_mat = np.cov(E_mat, rowvar=False)

    summary = {
        "corr_champ_abs": corr_champ_abs,
        "corr_champ_calib_g": corr_champ_calib_g,
        "corr_champ_calib_l": corr_champ_calib_l,
        "corr_champ_obs": corr_champ_obs,
        "local_error_field": {
            "r_neighbor_error": float(r_local_err),
            "p_neighbor_error": float(p_local_err),
            "r_random_error": float(r_rand_err),
            "use_local_error_correction": use_local_error_correction
        },
        "covariance_matrix": cov_mat.tolist()
    }

    with open("results/stage20/stage20_complementarity.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Complementarity and error field analysis completed.")
    print("=" * 80)

if __name__ == "__main__":
    main()
