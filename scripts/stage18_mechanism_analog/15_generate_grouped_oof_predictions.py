"""
Stage 18 - Step 15: Consolidate Grouped Out-Of-Fold and Benchmark Predictions
============================================================================
Per Stage 18 Sections 24 & 26:
  Consolidates all individual modeling streams under strict 5-fold PDB GroupKFold:
    1. Stage 14/15 Champion prediction
    2. Explicit WT->MUT transformation prediction
    3. 8 Mechanism specialists predictions
    4. Mechanism mixture prediction
    5. Contextual analog retrieval prediction
    6. Pairwise multitask encoder prediction
  Saves clean parquet tables for Train OOF (850) and Benchmark Zero-Shot (976).
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 15: CONSOLIDATE GROUPED OOF & BENCHMARK PREDICTIONS")
    print("=" * 80)

    # 1. Load Ground Truth & Champion Baselines
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    df_champ_oof = pd.read_parquet("results/stage18/base/stage14_champion_oof.parquet")
    df_champ_bm = pd.read_parquet("results/stage18/base/stage14_champion_bench.parquet")

    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float32)

    pred_col_oof = 'stage14_final_pred' if 'stage14_final_pred' in df_champ_oof.columns else ('stage14_oof_pred' if 'stage14_oof_pred' in df_champ_oof.columns else df_champ_oof.columns[-1])
    pred_col_bm = 'stage14_final_pred' if 'stage14_final_pred' in df_champ_bm.columns else ('stage14_bench_pred' if 'stage14_bench_pred' in df_champ_bm.columns else df_champ_bm.columns[-1])

    pred_champ_oof = df_champ_oof[pred_col_oof].values.astype(np.float32)
    pred_champ_bm = df_champ_bm[pred_col_bm].values.astype(np.float32)

    # 2. WT->MUT Transformation Regressor under 5-Fold GroupKFold
    X_tr_wt = np.load("data/stage18/wt_mut_features_train.npz")['X']
    X_bm_wt = np.load("data/stage18/wt_mut_features_bench.npz")['X']

    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values

    pred_wt_oof = np.zeros(len(df_train), dtype=np.float32)
    pred_wt_bm = np.zeros(len(df_bench), dtype=np.float32)
    fold_ids = np.zeros(len(df_train), dtype=int)

    for fold, (t_idx, v_idx) in enumerate(gkf.split(df_train, groups=groups)):
        fold_ids[v_idx] = fold
        reg = Ridge(alpha=10.0, random_state=42)
        reg.fit(X_tr_wt[t_idx], y_train[t_idx])
        pred_wt_oof[v_idx] = reg.predict(X_tr_wt[v_idx])
        pred_wt_bm += reg.predict(X_bm_wt) / 5.0

    # 3. Load Specialists Predictions
    spec_data = np.load("data/stage18/mechanism_specialist_predictions.npz")
    spec_oof = spec_data['oof_preds']     # (850, 8)
    spec_bm = spec_data['bench_preds']   # (976, 8)
    channels_list = spec_data['channel_names']

    # 4. Load Mechanism Mixture
    mix_data = np.load("data/stage18/mechanism_mixture_predictions.npz")
    pred_mix_oof = mix_data['oof_pred']
    pred_mix_bm = mix_data['bench_pred']

    # 5. Load Analog Retrieval Predictions
    ret_data = np.load("data/stage18/retrieval_predictions.npz")
    pred_analog_oof = ret_data['oof_pred']
    pred_analog_bm = ret_data['bench_pred']

    # 6. Load Pairwise Encoder Predictions
    pw_train = np.load("data/stage18/pairwise_embeddings_train.npz")
    pw_bench = np.load("data/stage18/pairwise_embeddings_bench.npz")
    pred_pw_oof = pw_train['y_hat']
    pred_pw_bm = pw_bench['y_hat']

    # Assemble Train OOF DataFrame
    oof_dict = {
        "mutation_id": df_train['mutation_id'],
        "pdb_id": df_train['pdb_id'],
        "fold": fold_ids,
        "y_true": y_train,
        "champion_pred": pred_champ_oof,
        "wt_mut_pred": pred_wt_oof,
        "mechanism_mixture_pred": pred_mix_oof,
        "analog_retrieval_pred": pred_analog_oof,
        "pairwise_pred": pred_pw_oof
    }
    for s_idx, ch in enumerate(channels_list):
        oof_dict[f"spec_{ch}_pred"] = spec_oof[:, s_idx]

    df_consolidated_oof = pd.DataFrame(oof_dict)
    oof_path = "results/stage18/stage18_oof_predictions.parquet"
    df_consolidated_oof.to_parquet(oof_path, index=False)

    # Assemble Benchmark DataFrame
    bm_dict = {
        "mutation_id": df_bench['mutation_id'],
        "pdb_id": df_bench['pdb_id'],
        "y_true": y_bench,
        "champion_pred": pred_champ_bm,
        "wt_mut_pred": pred_wt_bm,
        "mechanism_mixture_pred": pred_mix_bm,
        "analog_retrieval_pred": pred_analog_bm,
        "pairwise_pred": pred_pw_bm
    }
    for s_idx, ch in enumerate(channels_list):
        bm_dict[f"spec_{ch}_pred"] = spec_bm[:, s_idx]

    df_consolidated_bm = pd.DataFrame(bm_dict)
    bm_path = "data/stage18/stage18_stream_predictions_bench.parquet"
    df_consolidated_bm.to_parquet(bm_path, index=False)

    print(f"Consolidated Streams Summary:")
    print(f"  Train OOF Table:     {df_consolidated_oof.shape} saved to {oof_path}")
    print(f"  Benchmark Zero-Shot: {df_consolidated_bm.shape} saved to {bm_path}")
    print("=" * 80)


if __name__ == '__main__':
    main()
