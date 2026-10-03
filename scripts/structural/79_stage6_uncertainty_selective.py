"""
79_stage6_uncertainty_selective.py
Stage 6 - Script 79: Multi-Channel Uncertainty and Selective Inference
Section 13:
Formulates a unified composite uncertainty estimator combining:
  1. Epistemic Ensemble Standard Deviation
  2. Training Manifold Distance (KNN distance in WT feature space)
  3. Retrieval Incompatibility (1 - C_ret)
  4. Local Crystallographic B-Factor Flexibility

Evaluates:
  - Error vs Uncertainty correlation on Development and Frozen Test sets
  - Selective prediction performance across coverage thresholds: 50%, 60%, 70%, 80%, 90%, 100%

Outputs:
  - results/structural/stage6_uncertainty_selective.csv
  - artifacts/structural/stage6_best_model/uncertainty_selective_model.joblib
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
    print("STAGE 6 - SCRIPT 79: MULTI-CHANNEL UNCERTAINTY & SELECTIVE PREDICTION")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df = pd.read_parquet(master_path).merge(pd.read_parquet(scale_path), on="pair_id", how="left").merge(pd.read_parquet(ret_path), on=["pair_id", "split_partition"], how="left")

    target = "TARGET_delta_contacts"
    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    X_dev = dev_df[input_cols].fillna(0).values
    y_dev = dev_df[target].values

    X_test = test_df[input_cols].fillna(0).values
    y_test = test_df[target].values

    # Fit 10-model bootstrap ensemble on Dev
    sc = StandardScaler()
    X_dev_s = sc.fit_transform(X_dev)
    X_test_s = sc.transform(X_test)

    np.random.seed(42)
    models = []
    for _ in range(10):
        b_idx = np.random.choice(len(X_dev_s), size=len(X_dev_s), replace=True)
        m = Ridge(alpha=10.0).fit(X_dev_s[b_idx], y_dev[b_idx])
        models.append(m)

    # Dev and Test ensemble predictions
    dev_preds_arr = np.array([m.predict(X_dev_s) for m in models])
    dev_pred_mean = np.mean(dev_preds_arr, axis=0)
    dev_ens_std = np.std(dev_preds_arr, axis=0)

    test_preds_arr = np.array([m.predict(X_test_s) for m in models])
    test_pred_mean = np.mean(test_preds_arr, axis=0)
    test_ens_std = np.std(test_preds_arr, axis=0)

    # Manifold distance
    dev_dists = cdist(X_dev_s, X_dev_s)
    np.fill_diagonal(dev_dists, np.inf)
    dev_k5 = np.sort(dev_dists, axis=1)[:, 4]

    test_dists = cdist(X_test_s, X_dev_s)
    test_k5 = np.sort(test_dists, axis=1)[:, 4]

    # Composite Uncertainty Score (Standardized Rank Sum)
    # Higher = More uncertain / Riskier
    def comp_u(std_val, k5_val, sim_val, b_val):
        return (std_val / (np.std(std_val) + 1e-4) +
                k5_val / (np.std(k5_val) + 1e-4) +
                (1.0 - sim_val) / (np.std(1.0 - sim_val) + 1e-4) +
                b_val / (np.std(b_val) + 1e-4))

    u_dev = comp_u(dev_ens_std, dev_k5, dev_df["RETRIEVAL_sim_top1"].values, dev_df["INPUT_MECH_wt_b_factor_norm"].fillna(1.0).values)
    u_test = comp_u(test_ens_std, test_k5, test_df["RETRIEVAL_sim_top1"].values, test_df["INPUT_MECH_wt_b_factor_norm"].fillna(1.0).values)

    # Correlation with absolute error
    dev_err = np.abs(y_dev - dev_pred_mean)
    test_err = np.abs(y_test - test_pred_mean)

    sp_u_dev, _ = spearmanr(dev_err, u_dev)
    sp_u_test, _ = spearmanr(test_err, u_test)

    print(f"Composite Uncertainty vs Error Correlation:")
    print(f"  Development: Spearman = {sp_u_dev:+.4f}")
    print(f"  Frozen Test: Spearman = {sp_u_test:+.4f}")

    # Selective Prediction across coverage levels
    coverages = [0.50, 0.60, 0.70, 0.80, 0.90, 1.00]
    records = []

    print("\nSelective Prediction Across Coverage Levels:")
    for cov in coverages:
        # Cutoffs derived strictly from development quantiles
        cutoff = np.quantile(u_dev, cov)

        dev_mask = (u_dev <= cutoff)
        test_mask = (u_test <= cutoff)

        dev_y_sel = y_dev[dev_mask]
        dev_p_sel = dev_pred_mean[dev_mask]
        dev_rmse = np.sqrt(mean_squared_error(dev_y_sel, dev_p_sel))
        dev_mae = mean_absolute_error(dev_y_sel, dev_p_sel)
        dev_sp = spearmanr(dev_y_sel, dev_p_sel)[0]

        test_y_sel = y_test[test_mask]
        test_p_sel = test_pred_mean[test_mask]
        n_test_sel = int(np.sum(test_mask))
        if n_test_sel >= 3:
            test_rmse = np.sqrt(mean_squared_error(test_y_sel, test_p_sel))
            test_mae = mean_absolute_error(test_y_sel, test_p_sel)
            test_sp = spearmanr(test_y_sel, test_p_sel)[0]
        else:
            test_rmse, test_mae, test_sp = np.nan, np.nan, np.nan

        print(f"Coverage {cov*100:>3.0f}% | Dev RMSE: {dev_rmse:.2f}, Sp: {dev_sp:+.4f} || Test N={n_test_sel:2d}/26 | Test RMSE: {test_rmse:.2f}, Sp: {test_sp:+.4f}")

        records.append({
            "target_coverage": cov,
            "uncertainty_cutoff": cutoff,
            "dev_n": int(np.sum(dev_mask)),
            "dev_rmse": dev_rmse,
            "dev_mae": dev_mae,
            "dev_spearman": dev_sp,
            "test_n": n_test_sel,
            "test_rmse": test_rmse,
            "test_mae": test_mae,
            "test_spearman": test_sp
        })

    out_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage6_uncertainty_selective.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"uncertainty_df": out_df, "corr_dev": sp_u_dev, "corr_test": sp_u_test}, model_dir / "uncertainty_selective_model.joblib")
    print(f"[SAVED] {model_dir / 'uncertainty_selective_model.joblib'}")

if __name__ == "__main__":
    main()
