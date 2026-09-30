"""
Stage 20 - Step 17: Generate Grouped OOF Observation Model Predictions
======================================================================
Applies hierarchical observation model adjustments across folds:
  y_i = z_calib + b_source(i) + b_assay(i)
Strictly applies unknown offset (0.0) for benchmark with missing metadata.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.hierarchical_observation import HierarchicalObservationModel

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 17: GENERATE GROUPED OOF OBSERVATION PREDICTIONS")
    print("=" * 80)

    # 1. Load calibrated predictions
    data_calib = np.load("data/stage20/calibration_predictions.npz")
    oof_calib = data_calib['oof_local']
    bench_calib = data_calib['bench_local']

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")

    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)
    fold = df_train['fold'].values if 'fold' in df_train.columns else (np.arange(len(y_train)) % 5)

    sources_train = df_train['sources_combined'].tolist() if 'sources_combined' in df_train.columns else ['unknown'] * len(y_train)
    assays_train = df_train['experimental_method'].tolist() if 'experimental_method' in df_train.columns else ['unknown'] * len(y_train)

    sources_bench = df_bench['sources_combined'].tolist() if 'sources_combined' in df_bench.columns else ['unknown'] * len(df_bench)
    assays_bench = df_bench['experimental_method'].tolist() if 'experimental_method' in df_bench.columns else ['unknown'] * len(df_bench)

    oof_obs = np.zeros(len(y_train), dtype=np.float32)
    bench_obs_folds = np.zeros((5, len(df_bench)), dtype=np.float32)

    # 2. 5-fold cross-validation loop
    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]

        obs_m = HierarchicalObservationModel(lambda_source=15.0, lambda_assay=15.0)
        obs_m.fit(
            oof_calib[train_idx],
            y_train[train_idx],
            [sources_train[i] for i in train_idx],
            [assays_train[i] for i in train_idx]
        )

        oof_obs[val_idx] = obs_m.apply(
            oof_calib[val_idx],
            [sources_train[i] for i in val_idx],
            [assays_train[i] for i in val_idx]
        )

        bench_obs_folds[f] = obs_m.apply(bench_calib, sources_bench, assays_bench)

    bench_obs = np.mean(bench_obs_folds, axis=0)

    sst = np.sum((y_train - np.mean(y_train)) ** 2)
    sse = np.sum((y_train - oof_obs) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_train, oof_obs)[0, 1]
    mae = np.mean(np.abs(y_train - oof_obs))

    print(f"\nOOF Hierarchical Observation Model (Model K):")
    print(f"  Capital R² : {r2:.4f}")
    print(f"  Pearson r  : {r:.4f}")
    print(f"  MAE        : {mae:.4f}")

    np.savez_compressed(
        "data/stage20/observation_predictions.npz",
        oof_obs=oof_obs,
        bench_obs=bench_obs,
        bench_obs_folds=bench_obs_folds
    )

    summary = {
        "r2_oof": float(r2),
        "r_oof": float(r),
        "mae_oof": float(mae),
        "sse_oof": float(sse)
    }
    with open("results/stage20/stage20_oof_observation_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Observation model predictions generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
