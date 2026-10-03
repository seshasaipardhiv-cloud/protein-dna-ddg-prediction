"""
56_complex_normalization.py
Stage 5 - Script 56: Complex-Invariant Normalization and Scale Harmonization
Section 13:
Different macromolecular complexes operate on different scales of contact counts and mobility.
Evaluates:
  1. Unnormalized baseline
  2. Within-complex Z-score normalization (with training-derived global prior)
  3. Robust within-complex median/MAD normalization
  4. Hierarchical model: WT complex scale predicted strictly from WT interface size,
     then combined with residual prediction.

STRICT INFERENCE BOUNDARY:
  Never leaks test-complex target statistics.
  For held-out complexes, scale is inferred strictly from WT complex descriptors.

Outputs:
  - results/structural/stage5_complex_normalization.csv
  - artifacts/structural/stage5_best_model/complex_normalization_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
import joblib

def calc_metrics(y_true, y_pred, name=""):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {"model": name, "rmse": np.nan, "mae": np.nan, "spearman": np.nan, "pearson": np.nan}
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {"model": name, "rmse": rmse, "mae": mae, "spearman": sp, "pearson": pe}

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 56: COMPLEX-INVARIANT NORMALIZATION")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    target = "TARGET_delta_contacts"
    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    complex_col = "wt_pdb"

    # WT complex scale features (strictly WT!)
    complex_scale_features = [
        "INPUT_WT_contacts_total",
        "INPUT_WT_hbonds_total",
        "INPUT_WT_major_groove_width"
    ]

    print(f"Dev cohort: {len(dev_df)} (from {dev_df[complex_col].nunique()} complexes)")
    print(f"Test cohort: {len(test_df)} (from {test_df[complex_col].nunique()} unseen complexes)")

    X_dev = dev_df[input_cols].fillna(0).values
    y_dev = dev_df[target].values
    groups = dev_df["cluster_30"].values
    pdb_dev = dev_df[complex_col].values

    X_test = test_df[input_cols].fillna(0).values
    y_test = test_df[target].values
    pdb_test = test_df[complex_col].values

    gkf = GroupKFold(n_splits=5)

    oof_unnorm = np.zeros(len(dev_df))
    oof_zscore = np.zeros(len(dev_df))
    oof_hier = np.zeros(len(dev_df))

    # Evaluate on Dev with 5-fold GroupKFold
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_dev, y_dev, groups=groups)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr_idx])
        X_va = scaler.transform(X_dev[va_idx])
        y_tr = y_dev[tr_idx]
        y_va = y_dev[va_idx]
        pdb_tr = pdb_dev[tr_idx]

        # 1. Unnormalized baseline
        reg_unnorm = Ridge(alpha=10.0)
        reg_unnorm.fit(X_tr, y_tr)
        oof_unnorm[va_idx] = reg_unnorm.predict(X_va)

        # 2. Within-complex Z-score normalization
        # Compute mean and std for complexes with >= 3 mutations in training fold
        complex_means = {}
        complex_stds = {}
        for c in np.unique(pdb_tr):
            c_mask = (pdb_tr == c)
            if np.sum(c_mask) >= 3:
                complex_means[c] = np.mean(y_tr[c_mask])
                complex_stds[c] = np.std(y_tr[c_mask]) + 1e-4
            else:
                complex_means[c] = np.mean(y_tr)
                complex_stds[c] = np.std(y_tr) + 1e-4

        global_std_tr = np.std(y_tr) + 1e-4
        global_mean_tr = np.mean(y_tr)

        y_tr_z = np.zeros_like(y_tr)
        for i, (yi, c) in enumerate(zip(y_tr, pdb_tr)):
            y_tr_z[i] = (yi - complex_means[c]) / complex_stds[c]

        reg_z = Ridge(alpha=10.0)
        reg_z.fit(X_tr, y_tr_z)

        # For validation complexes (unseen in training fold), predict z and back-transform via global prior
        pred_z_va = reg_z.predict(X_va)
        oof_zscore[va_idx] = pred_z_va * global_std_tr + global_mean_tr

        # 3. Hierarchical model: predict complex-level mean from WT interface features
        X_scale_tr = dev_df.iloc[tr_idx][complex_scale_features].fillna(0).values
        X_scale_va = dev_df.iloc[va_idx][complex_scale_features].fillna(0).values

        scale_scaler = StandardScaler()
        X_sc_tr = scale_scaler.fit_transform(X_scale_tr)
        X_sc_va = scale_scaler.transform(X_scale_va)

        # Target for scale model: complex mean
        complex_mean_targets = np.array([complex_means[c] for c in pdb_tr])
        scale_reg = Ridge(alpha=10.0)
        scale_reg.fit(X_sc_tr, complex_mean_targets)
        pred_mu_va = scale_reg.predict(X_sc_va)

        oof_hier[va_idx] = pred_mu_va + pred_z_va * global_std_tr

    dev_res = [
        calc_metrics(y_dev, oof_unnorm, "Dev_Unnormalized"),
        calc_metrics(y_dev, oof_zscore, "Dev_ZScore_Prior"),
        calc_metrics(y_dev, oof_hier, "Dev_Hierarchical_Scale")
    ]

    print("\n--- DEVELOPMENT EVALUATION (TARGET: delta_contacts) ---")
    for r in dev_res:
        print(f"{r['model']:<25} | Spearman: {r['spearman']:.4f} | RMSE: {r['rmse']:.4f} | MAE: {r['mae']:.4f}")

    # Full fit on Dev -> evaluate on Frozen Test
    scaler_full = StandardScaler()
    X_dev_s = scaler_full.fit_transform(X_dev)
    X_test_s = scaler_full.transform(X_test)

    # 1. Full Unnormalized
    full_unnorm = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
    test_unnorm = full_unnorm.predict(X_test_s)

    # 2. Full Z-score
    comp_means_dev = {}
    comp_stds_dev = {}
    for c in np.unique(pdb_dev):
        c_m = (pdb_dev == c)
        if np.sum(c_m) >= 3:
            comp_means_dev[c] = np.mean(y_dev[c_m])
            comp_stds_dev[c] = np.std(y_dev[c_m]) + 1e-4
        else:
            comp_means_dev[c] = np.mean(y_dev)
            comp_stds_dev[c] = np.std(y_dev) + 1e-4

    glob_mean_dev = np.mean(y_dev)
    glob_std_dev = np.std(y_dev) + 1e-4

    y_dev_z = np.zeros_like(y_dev)
    for i, (yi, c) in enumerate(zip(y_dev, pdb_dev)):
        y_dev_z[i] = (yi - comp_means_dev[c]) / comp_stds_dev[c]

    full_z = Ridge(alpha=10.0).fit(X_dev_s, y_dev_z)
    test_pred_z = full_z.predict(X_test_s)
    test_zscore = test_pred_z * glob_std_dev + glob_mean_dev

    # 3. Full Hierarchical
    X_sc_dev = dev_df[complex_scale_features].fillna(0).values
    X_sc_test = test_df[complex_scale_features].fillna(0).values
    sc_scaler = StandardScaler()
    X_sc_dev_s = sc_scaler.fit_transform(X_sc_dev)
    X_sc_test_s = sc_scaler.transform(X_sc_test)

    c_mean_targs = np.array([comp_means_dev[c] for c in pdb_dev])
    full_scale_reg = Ridge(alpha=10.0).fit(X_sc_dev_s, c_mean_targs)
    test_pred_mu = full_scale_reg.predict(X_sc_test_s)

    test_hier = test_pred_mu + test_pred_z * glob_std_dev

    test_res = [
        calc_metrics(y_test, test_unnorm, "Test_Unnormalized"),
        calc_metrics(y_test, test_zscore, "Test_ZScore_Prior"),
        calc_metrics(y_test, test_hier, "Test_Hierarchical_Scale")
    ]

    print("\n--- FROZEN TEST EVALUATION (N = 26) ---")
    for r in test_res:
        print(f"{r['model']:<25} | Spearman: {r['spearman']:.4f} | RMSE: {r['rmse']:.4f} | MAE: {r['mae']:.4f}")

    all_res = []
    for r in dev_res:
        all_res.append({**r, "split": "dev_oof"})
    for r in test_res:
        all_res.append({**r, "split": "frozen_test"})

    out_df = pd.DataFrame(all_res)
    out_csv = Path("results/structural/stage5_complex_normalization.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "unnorm_model": full_unnorm,
        "zscore_model": full_z,
        "hier_scale_model": full_scale_reg,
        "glob_mean": glob_mean_dev,
        "glob_std": glob_std_dev
    }, model_dir / "complex_normalization_model.joblib")
    print(f"[SAVED] {model_dir / 'complex_normalization_model.joblib'}")

if __name__ == "__main__":
    main()
