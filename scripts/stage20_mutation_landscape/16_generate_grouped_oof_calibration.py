"""
Stage 20 - Step 16: Generate Grouped OOF Calibration Predictions
================================================================
Maps latent relative scores z onto absolute scale within each fold:
  - Global monotonic spline calibration (Model D)
  - Contextual calibration (Model E)
Guarantees fold isolation and monotonicity.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage20.absolute_calibrator import MonotonicSplineCalibrator, ContextualCalibrator

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 16: GENERATE GROUPED OOF CALIBRATION PREDICTIONS")
    print("=" * 80)

    # 1. Load data
    data_rel = np.load("data/stage20/relative_predictions.npz")
    oof_z = data_rel['oof_z']
    bench_z = data_rel['bench_z']
    bench_z_folds = data_rel['bench_z_folds']

    data_x_train = np.load("data/stage20/mutation_state_train.npz")
    data_x_bench = np.load("data/stage20/mutation_state_bench.npz")
    X_train = data_x_train['X']
    X_bench = data_x_bench['X']
    N_train = len(X_train)
    N_bench = len(X_bench)

    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    y_col = 'normalized_ddg_median' if 'normalized_ddg_median' in df_train.columns else (
        'target' if 'target' in df_train.columns else 'DeltaDeltaG'
    )
    y_train = df_train[y_col].values.astype(np.float32)
    fold = df_train['fold'].values if 'fold' in df_train.columns else (np.arange(N_train) % 5)

    oof_global = np.zeros(N_train, dtype=np.float32)
    oof_local = np.zeros(N_train, dtype=np.float32)

    bench_global_folds = np.zeros((5, N_bench), dtype=np.float32)
    bench_local_folds = np.zeros((5, N_bench), dtype=np.float32)

    # 2. Fit fold-isolated calibrators
    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]

        z_tr, y_tr = oof_z[train_idx], y_train[train_idx]
        z_val = oof_z[val_idx]
        ctx_tr = X_train[train_idx, 20:28]
        ctx_val = X_train[val_idx, 20:28]

        # Global Spline
        calib_g = MonotonicSplineCalibrator(n_bins=12).fit(z_tr, y_tr)
        oof_global[val_idx] = calib_g.predict(z_val)
        bench_global_folds[f] = calib_g.predict(bench_z_folds[f])

        # Local / Contextual
        calib_l = ContextualCalibrator(use_gbdt=True).fit(z_tr, ctx_tr, y_tr)
        oof_local[val_idx] = calib_l.predict(z_val, ctx_val)
        bench_local_folds[f] = calib_l.predict(bench_z_folds[f], X_bench[:, 20:28])

    bench_global = np.mean(bench_global_folds, axis=0)
    bench_local = np.mean(bench_local_folds, axis=0)

    sst = np.sum((y_train - np.mean(y_train)) ** 2)
    def calc_metrics(y_true, y_p):
        sse = np.sum((y_true - y_p) ** 2)
        r2 = 1.0 - (sse / sst)
        mae = np.mean(np.abs(y_true - y_p))
        r = np.corrcoef(y_true, y_p)[0, 1]
        return float(r2), float(r), float(mae), float(sse)

    r2_g, r_g, mae_g, sse_g = calc_metrics(y_train, oof_global)
    r2_l, r_l, mae_l, sse_l = calc_metrics(y_train, oof_local)

    print(f"\nOOF Global Calibrated Model (Model D): R²={r2_g:.4f}, r={r_g:.4f}, MAE={mae_g:.4f}")
    print(f"OOF Local Context Calibrated (Model E): R²={r2_l:.4f}, r={r_l:.4f}, MAE={mae_l:.4f}")

    np.savez_compressed(
        "data/stage20/calibration_predictions.npz",
        oof_global=oof_global,
        oof_local=oof_local,
        bench_global=bench_global,
        bench_local=bench_local,
        bench_global_folds=bench_global_folds,
        bench_local_folds=bench_local_folds
    )

    summary = {
        "global_calibration": {"r2_oof": r2_g, "r_oof": r_g, "mae_oof": mae_g, "sse_oof": sse_g},
        "local_calibration": {"r2_oof": r2_l, "r_oof": r_l, "mae_oof": mae_l, "sse_oof": sse_l}
    }
    with open("results/stage20/stage20_oof_calibration_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Grouped OOF calibration predictions generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
