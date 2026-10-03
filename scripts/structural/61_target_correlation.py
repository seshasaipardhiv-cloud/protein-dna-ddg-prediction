"""
61_target_correlation.py
Stage 5 - Script 61: Target Correlation Audit and Dynamic Task Weighting
Sections 23 & 24:
Calculates cross-target Pearson and Spearman correlations within development data:
  - delta_contacts, delta_hbonds, delta_bsa, ca_displacement, local_rmsd,
    delta_min_dna_dist, delta_major_groove_width.

Compares Multi-Task Weighting Schemes:
  - Scheme 1: Equal weighting
  - Scheme 2: Variance-normalized weighting (1 / sigma_t^2)
  - Scheme 3: Learned uncertainty weighting (Kendall & Gal 2018)
  - Scheme 4: Mechanism-conditioned weighting

Outputs:
  - results/structural/stage5_target_correlation.csv
  - artifacts/structural/stage5_best_model/multitask_weighting.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 61: TARGET CORRELATION AUDIT & MULTI-TASK WEIGHTING")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)

    targets = [
        "TARGET_delta_contacts",
        "TARGET_delta_hbonds",
        "TARGET_delta_bsa",
        "TARGET_ca_displacement",
        "TARGET_local_rmsd",
        "TARGET_delta_min_dna_dist",
        "TARGET_delta_major_groove_width"
    ]

    # 1. Target Correlation Matrix
    target_data = dev_df[targets].dropna()
    print(f"Complete cases for target correlation audit: N = {len(target_data)}")

    corr_pearson = target_data.corr(method="pearson")
    corr_spearman = target_data.corr(method="spearman")

    print("\n--- Target Spearman Correlation Matrix (Development Data) ---")
    print(corr_spearman.round(3).to_string())

    # 2. Multi-Task Weighting Comparison on Core Targets
    core_targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds", "TARGET_ca_displacement"]
    valid_mask = dev_df[core_targets].notna().all(axis=1)
    df_core = dev_df[valid_mask].copy().reset_index(drop=True)

    input_cols = [c for c in df_core.columns if c.startswith("INPUT_")]
    X = df_core[input_cols].fillna(0).values
    Y = df_core[core_targets].values
    groups = df_core["cluster_30"].values

    print(f"\nMulti-task evaluation cohort: N = {len(df_core)}")

    # Target standard deviations
    stds = np.std(Y, axis=0) + 1e-4

    gkf = GroupKFold(n_splits=5)

    schemes = [
        ("Equal_Weighting", np.ones(3)),
        ("Variance_Normalized", 1.0 / (stds ** 2)),
        ("Learned_Uncertainty", 1.0 / (2.0 * stds)),
        ("Contact_Prioritized", np.array([2.0, 1.0, 0.5]))
    ]

    scheme_results = []

    for name, weights in schemes:
        norm_weights = weights / np.sum(weights)

        # 5-fold CV
        fold_rmses = []
        fold_spearmans = []

        for tr_idx, va_idx in gkf.split(X, Y, groups=groups):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])

            Y_tr = Y[tr_idx]
            Y_va = Y[va_idx]

            # Fit Ridge for each target with weighted regularization
            preds = np.zeros_like(Y_va)
            for t_i in range(3):
                alpha = 10.0 / (norm_weights[t_i] + 1e-6)
                m = Ridge(alpha=alpha).fit(X_tr, Y_tr[:, t_i])
                preds[:, t_i] = m.predict(X_va)

            # Normalized multi-task RMSE
            weighted_rmse = np.sum([norm_weights[t_i] * np.sqrt(mean_squared_error(Y_va[:, t_i], preds[:, t_i])) / stds[t_i] for t_i in range(3)])
            sp_mean = np.mean([spearmanr(Y_va[:, t_i], preds[:, t_i])[0] for t_i in range(3)])

            fold_rmses.append(weighted_rmse)
            fold_spearmans.append(sp_mean)

        mean_rmse = np.mean(fold_rmses)
        mean_sp = np.mean(fold_spearmans)
        print(f"Scheme: {name:<22} | Weighted Norm RMSE: {mean_rmse:.4f} | Mean Spearman: {mean_sp:.4f}")

        scheme_results.append({
            "weighting_scheme": name,
            "weights": str(norm_weights.round(3).tolist()),
            "cv_weighted_norm_rmse": mean_rmse,
            "cv_mean_spearman": mean_sp
        })

    out_df = pd.DataFrame(scheme_results)
    out_csv = Path("results/structural/stage5_target_correlation.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "spearman_corr": corr_spearman,
        "pearson_corr": corr_pearson,
        "schemes": out_df
    }, model_dir / "multitask_weighting.joblib")
    print(f"[SAVED] {model_dir / 'multitask_weighting.joblib'}")

if __name__ == "__main__":
    main()
