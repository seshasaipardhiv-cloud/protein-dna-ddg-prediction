"""
Stage 20 - Step 18: Build Champion Error Field (Head B)
======================================================
Trains low-capacity residual correction field on champion errors:
  r_champ = y - y_hat_champ
Predicts correction r_hat using relative landscape, calibration, and uncertainty features.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.champion_error_field import ChampionErrorField

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 18: BUILD CHAMPION ERROR FIELD (HEAD B)")
    print("=" * 80)

    # 1. Load champion predictions
    df_champ_oof = pd.read_parquet("results/stage20/base/stage14_champion_oof.parquet")
    df_champ_bench = pd.read_parquet("results/stage20/base/stage14_champion_bench.parquet")

    y_true_tr = df_champ_oof['y_true'].values if 'y_true' in df_champ_oof.columns else df_champ_oof['target'].values
    y_champ_oof = df_champ_oof['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_oof.columns else df_champ_oof['y_pred'].values
    y_champ_bench = df_champ_bench['stage14_final_pred'].values if 'stage14_final_pred' in df_champ_bench.columns else df_champ_bench['y_pred'].values

    r_champ_oof = y_true_tr - y_champ_oof
    print(f"Champion OOF Mean Absolute Residual: {np.mean(np.abs(r_champ_oof)):.4f}")
    print(f"Champion OOF Residual Std           : {np.std(r_champ_oof):.4f}")

    # 2. Assemble Head B feature matrices
    rel_data = np.load("data/stage20/relative_predictions.npz")
    calib_data = np.load("data/stage20/calibration_predictions.npz")
    obs_data = np.load("data/stage20/observation_predictions.npz")
    neigh_tr = np.load("data/stage20/neighborhoods_train.npz")
    neigh_bm = np.load("data/stage20/neighborhoods_bench.npz")
    state_tr = np.load("data/stage20/mutation_state_train.npz")['X']
    state_bm = np.load("data/stage20/mutation_state_bench.npz")['X']

    # Features: [z, y_calib, y_obs, support_density, neighbor_mean, novelty, champ_pred]
    def assemble_field_features(z, y_calib, y_obs, neigh, state, champ_pred):
        return np.column_stack([
            z.reshape(-1, 1),
            y_calib.reshape(-1, 1),
            y_obs.reshape(-1, 1),
            neigh['support_density'].reshape(-1, 1),
            neigh['neighbor_y_mean'].reshape(-1, 1),
            state[:, 76:77],  # novelty
            champ_pred.reshape(-1, 1)
        ]).astype(np.float32)

    X_field_tr = assemble_field_features(
        rel_data['oof_z'], calib_data['oof_local'], obs_data['oof_obs'],
        neigh_tr, state_tr, y_champ_oof
    )
    X_field_bm = assemble_field_features(
        rel_data['bench_z'], calib_data['bench_local'], obs_data['bench_obs'],
        neigh_bm, state_bm, y_champ_bench
    )

    # 3. 5-fold cross-validation on champion residuals
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    fold = df_train['fold'].values if 'fold' in df_train.columns else (np.arange(len(y_true_tr)) % 5)

    oof_r_hat = np.zeros(len(y_true_tr), dtype=np.float32)
    bench_r_hat_folds = np.zeros((5, len(y_champ_bench)), dtype=np.float32)

    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]

        field_model = ChampionErrorField(model_type='ridge', alpha_ridge=25.0)
        field_model.fit(X_field_tr[train_idx], r_champ_oof[train_idx])

        oof_r_hat[val_idx] = field_model.predict(X_field_tr[val_idx])
        bench_r_hat_folds[f] = field_model.predict(X_field_bm)

    bench_r_hat = np.mean(bench_r_hat_folds, axis=0)

    # Correlation between true residual and predicted residual
    r_corr = float(np.corrcoef(r_champ_oof, oof_r_hat)[0, 1])
    r2_resid = 1.0 - (np.sum((r_champ_oof - oof_r_hat) ** 2) / np.sum((r_champ_oof - np.mean(r_champ_oof)) ** 2))
    print(f"\nChampion Residual Correlation r(r_true, r_hat) : {r_corr:.4f}")
    print(f"Residual Variance Explained                      : {r2_resid * 100:.2f}%")

    np.savez_compressed(
        "data/stage20/error_field_predictions.npz",
        oof_r_hat=oof_r_hat,
        bench_r_hat=bench_r_hat,
        bench_r_hat_folds=bench_r_hat_folds
    )

    summary = {
        "r_corr": r_corr,
        "r2_resid": float(r2_resid),
        "mean_abs_residual": float(np.mean(np.abs(r_champ_oof)))
    }
    with open("results/stage20/stage20_error_field_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Champion error correction field successfully generated.")
    print("=" * 80)

if __name__ == "__main__":
    main()
