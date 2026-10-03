"""
63_selective_prediction.py
Stage 5 - Script 63: Selective Structural Prediction (Predict vs Defer)
Section 17:
Evaluates model accuracy as coverage varies across:
  50%, 60%, 70%, 80%, 90%, 100%

Selection mechanism:
  Uses Manifold Support Score and Ensemble Std (strictly inference features, zero test targets).
  Derives decision cutoffs strictly from development quantiles.

Outputs:
  - results/structural/stage5_selective_prediction.csv
  - artifacts/structural/stage5_best_model/selective_prediction_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 63: SELECTIVE PREDICTION (PREDICT VS DEFER)")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    target = "TARGET_delta_contacts"
    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]

    X_dev = dev_df[input_cols].fillna(0).values
    y_dev = dev_df[target].values
    groups_dev = dev_df["cluster_30"].values

    X_test = test_df[input_cols].fillna(0).values
    y_test = test_df[target].values

    # Fit ensemble and support score on full dev
    scaler = StandardScaler()
    X_dev_s = scaler.fit_transform(X_dev)
    X_test_s = scaler.transform(X_test)

    # 10 bootstrap models
    np.random.seed(42)
    models = []
    for _ in range(10):
        b_idx = np.random.choice(len(X_dev_s), size=len(X_dev_s), replace=True)
        m = Ridge(alpha=10.0).fit(X_dev_s[b_idx], y_dev[b_idx])
        models.append(m)

    # Predictions and uncertainties
    dev_preds = np.array([m.predict(X_dev_s) for m in models])
    dev_mean_pred = np.mean(dev_preds, axis=0)
    dev_ens_std = np.std(dev_preds, axis=0)

    # Support score
    dev_dists = cdist(X_dev_s, X_dev_s, metric="euclidean")
    np.fill_diagonal(dev_dists, np.inf)
    dev_k5 = np.sort(dev_dists, axis=1)[:, 4]
    dev_support = 1.0 / (1.0 + dev_k5)

    # Combined confidence score (higher is more confident)
    dev_conf = dev_support / (dev_ens_std + 1e-4)

    test_preds = np.array([m.predict(X_test_s) for m in models])
    test_mean_pred = np.mean(test_preds, axis=0)
    test_ens_std = np.std(test_preds, axis=0)

    test_dists = cdist(X_test_s, X_dev_s, metric="euclidean")
    test_k5 = np.sort(test_dists, axis=1)[:, 4]
    test_support = 1.0 / (1.0 + test_k5)
    test_conf = test_support / (test_ens_std + 1e-4)

    coverages = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    records = []

    print("\n--- Coverage vs Performance Sweep ---")
    for cov in coverages:
        # Threshold derived strictly from development data
        cutoff = np.quantile(dev_conf, 1.0 - cov)

        dev_mask = (dev_conf >= cutoff)
        test_mask = (test_conf >= cutoff)

        # Dev metrics
        y_dev_sub = y_dev[dev_mask]
        p_dev_sub = dev_mean_pred[dev_mask]
        dev_rmse = np.sqrt(mean_squared_error(y_dev_sub, p_dev_sub))
        dev_mae = mean_absolute_error(y_dev_sub, p_dev_sub)
        dev_sp = spearmanr(y_dev_sub, p_dev_sub)[0] if len(y_dev_sub) > 2 else np.nan

        # Test metrics
        y_test_sub = y_test[test_mask]
        p_test_sub = test_mean_pred[test_mask]
        actual_test_cov = len(y_test_sub) / len(test_df)
        if len(y_test_sub) >= 3:
            test_rmse = np.sqrt(mean_squared_error(y_test_sub, p_test_sub))
            test_mae = mean_absolute_error(y_test_sub, p_test_sub)
            test_sp = spearmanr(y_test_sub, p_test_sub)[0]
        else:
            test_rmse, test_mae, test_sp = np.nan, np.nan, np.nan

        print(f"Coverage: {cov*100:>3.0f}% | Dev RMSE: {dev_rmse:.4f} | Dev MAE: {dev_mae:.4f} | Dev Sp: {dev_sp:.4f} || Test Retained: {len(y_test_sub)}/{len(test_df)} | Test RMSE: {test_rmse:.4f} | Test MAE: {test_mae:.4f} | Test Sp: {test_sp:.4f}")

        records.append({
            "target_coverage": cov,
            "confidence_cutoff": cutoff,
            "dev_n": int(np.sum(dev_mask)),
            "dev_rmse": dev_rmse,
            "dev_mae": dev_mae,
            "dev_spearman": dev_sp,
            "test_n": int(np.sum(test_mask)),
            "test_actual_coverage": actual_test_cov,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_spearman": test_sp
        })

    res_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage5_selective_prediction.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"selective_results": res_df}, model_dir / "selective_prediction_model.joblib")
    print(f"[SAVED] {model_dir / 'selective_prediction_model.joblib'}")

if __name__ == "__main__":
    main()
