"""
Stage 20 - Step 15: Generate Grouped OOF Direct Absolute Predictions
===================================================================
Fits direct absolute regression model (Model B) across 5-fold PDB GroupKFold:
  - Generates y_abs_oof (850,)
  - Generates y_abs_bench (976,)
Evaluates standalone baseline performance of structured mutation state.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge

def main():
    print("=" * 80)
    print("STAGE 20 - STEP 15: GENERATE GROUPED OOF ABSOLUTE PREDICTIONS")
    print("=" * 80)

    # 1. Load data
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

    oof_abs = np.zeros(N_train, dtype=np.float32)
    bench_abs_folds = np.zeros((5, N_bench), dtype=np.float32)

    for f in range(5):
        val_idx = np.where(fold == f)[0]
        train_idx = np.where(fold != f)[0]

        X_tr, y_tr = X_train[train_idx], y_train[train_idx]
        X_val = X_train[val_idx]

        reg = lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.04,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42 + f,
            verbose=-1
        )
        reg.fit(X_tr, y_tr)

        oof_abs[val_idx] = reg.predict(X_val)
        bench_abs_folds[f] = reg.predict(X_bench)

    bench_abs = np.mean(bench_abs_folds, axis=0)

    sst = np.sum((y_train - np.mean(y_train)) ** 2)
    sse = np.sum((y_train - oof_abs) ** 2)
    r2 = 1.0 - (sse / sst)
    r = np.corrcoef(y_train, oof_abs)[0, 1]
    mae = np.mean(np.abs(y_train - oof_abs))

    print(f"\nOOF Direct Absolute Model (5-fold CV):")
    print(f"  Capital R² : {r2:.4f}")
    print(f"  Pearson r  : {r:.4f}")
    print(f"  MAE        : {mae:.4f}")

    np.savez_compressed(
        "data/stage20/absolute_predictions.npz",
        oof_abs=oof_abs,
        bench_abs=bench_abs,
        bench_abs_folds=bench_abs_folds
    )

    summary = {
        "r2_oof": float(r2),
        "r_oof": float(r),
        "mae_oof": float(mae),
        "sse_oof": float(sse)
    }
    with open("results/stage20/stage20_oof_absolute_summary.json", "w") as fp:
        json.dump(summary, fp, indent=2)

    print("Grouped OOF direct absolute predictions generated successfully.")
    print("=" * 80)

if __name__ == "__main__":
    main()
