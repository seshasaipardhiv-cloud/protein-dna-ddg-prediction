"""
Stage 18 - Step 13: Train Contextual Analog Retrieval Regressors
================================================================
Per Stage 18 Sections 13, 15, & 16:
  Trains retrieval-augmented models that learn from analog-derived features:
    - Direct top-1 nearest analog
    - Distance-weighted local kernel mean (k=10)
    - Supervised contextual retrieval GBDT / Ridge model
  Evaluated under strict 5-fold PDB GroupKFold on Train (850) and zero-shot Bench (976).
  Saves predictions and models to data/stage18/ and models/stage18/.
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
import lightgbm as lgb

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 18 - STEP 13: TRAIN CONTEXTUAL ANALOG RETRIEVAL REGRESSORS")
    print("=" * 80)

    # 1. Load Data
    df_train = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_train_dataset.parquet")
    df_bench = pd.read_parquet("data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet")
    y_train = df_train['normalized_ddg_median'].values.astype(np.float32)
    y_bench = df_bench['normalized_ddg_median'].values.astype(np.float32)

    train_analog = np.load("data/stage18/analog_features_train.npz")['X']
    bench_analog = np.load("data/stage18/analog_features_bench.npz")['X']

    # Also include local geometry + pairwise embeddings
    train_geom = np.load("data/stage18/local_geometry_train.npz")['X']
    bench_geom = np.load("data/stage18/local_geometry_bench.npz")['X']

    train_pw = np.load("data/stage18/pairwise_embeddings_train.npz")['Z']
    bench_pw = np.load("data/stage18/pairwise_embeddings_bench.npz")['Z']

    X_train = np.column_stack([train_analog, train_geom, train_pw])
    X_bench = np.column_stack([bench_analog, bench_geom, bench_pw])

    # 2. Baseline Non-parametric retrieval estimators:
    # y_1 is column 0, y_wmean_10 is column 7
    y1_oof = train_analog[:, 0]
    y1_bench = bench_analog[:, 0]
    yw10_oof = train_analog[:, 7]
    yw10_bench = bench_analog[:, 7]

    r_y1_oof = float(np.corrcoef(y_train, y1_oof)[0, 1])
    r_y1_bm = float(np.corrcoef(y_bench, y1_bench)[0, 1])
    r_yw10_oof = float(np.corrcoef(y_train, yw10_oof)[0, 1])
    r_yw10_bm = float(np.corrcoef(y_bench, yw10_bench)[0, 1])

    print(f"Non-Parametric Retrieval Baselines:")
    print(f"  Top-1 Nearest Analog:    OOF r={r_y1_oof:+.4f} | Bench r={r_y1_bm:+.4f}")
    print(f"  Weighted Local Mean (10): OOF r={r_yw10_oof:+.4f} | Bench r={r_yw10_bm:+.4f}")

    # 3. Supervised Contextual GBDT Regressor under 5-Fold PDB GroupKFold
    gkf = GroupKFold(n_splits=5)
    groups = df_train['pdb_id'].values

    oof_supervised = np.zeros(len(df_train), dtype=np.float32)
    bench_supervised = np.zeros(len(df_bench), dtype=np.float32)
    models = []

    for fold, (t_idx, v_idx) in enumerate(gkf.split(df_train, groups=groups)):
        model = lgb.LGBMRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.035,
            num_leaves=7,
            min_child_samples=15,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            verbosity=-1
        )
        model.fit(X_train[t_idx], y_train[t_idx])
        oof_supervised[v_idx] = model.predict(X_train[v_idx])
        bench_supervised += model.predict(X_bench) / 5.0
        models.append(model)

    r_sup_oof = float(np.corrcoef(y_train, oof_supervised)[0, 1])
    mae_sup_oof = float(np.mean(np.abs(y_train - oof_supervised)))

    r_sup_bm = float(np.corrcoef(y_bench, bench_supervised)[0, 1])
    mae_sup_bm = float(np.mean(np.abs(y_bench - bench_supervised)))
    sse_sup_bm = float(np.sum((y_bench - bench_supervised) ** 2))
    r2_sup_bm = 1.0 - (sse_sup_bm / 1444.0118)

    print(f"\nSupervised Contextual Retrieval Regressor:")
    print(f"  OOF:   r={r_sup_oof:+.4f}, MAE={mae_sup_oof:.4f}")
    print(f"  Bench: R²={r2_sup_bm:+.4f}, r={r_sup_bm:+.4f}, MAE={mae_sup_bm:.4f}, SSE={sse_sup_bm:.4f}")

    # Save predictions
    np.savez_compressed(
        "data/stage18/retrieval_predictions.npz",
        oof_pred=oof_supervised,
        bench_pred=bench_supervised,
        y1_oof=y1_oof,
        y1_bench=y1_bench,
        yw10_oof=yw10_oof,
        yw10_bench=yw10_bench
    )

    with open("models/stage18/retrieval_models.pkl", 'wb') as f:
        pickle.dump(models, f)

    results = [
        {"model": "Top-1 Nearest Analog", "OOF_r": r_y1_oof, "Bench_r": r_y1_bm},
        {"model": "Weighted Mean (k=10)", "OOF_r": r_yw10_oof, "Bench_r": r_yw10_bm},
        {"model": "Contextual Retrieval GBDT", "OOF_r": r_sup_oof, "Bench_r": r_sup_bm, "Bench_R2": r2_sup_bm, "Bench_SSE": sse_sup_bm}
    ]
    pd.DataFrame(results).to_csv("results/stage18/retrieval_models_cv_results.csv", index=False)

    print(f"Saved retrieval models and predictions to models/stage18/ and data/stage18/.")
    print("=" * 80)


if __name__ == '__main__':
    main()
