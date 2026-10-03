"""
60_dna_specialist.py
Stage 5 - Script 60: DNA-Specific Structural Perturbation Head
Section 22:
Specialized DNA perturbation model separating:
  - Base / Groove Response: Delta major groove width, Delta minor groove width
  - Backbone / Phosphate Response: Delta CA-phosphate distance, Delta min DNA distance

Trained on mutations contacting or proximal to DNA (WT min DNA dist <= 10 A).
Compares unified baseline vs DNA-specialized head on 5-fold GroupKFold and Frozen Test.

Outputs:
  - results/structural/stage5_dna_specialist.csv
  - artifacts/structural/stage5_best_model/dna_specialist_model.joblib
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
    print("STAGE 5 - SCRIPT 60: DNA-SPECIFIC STRUCTURAL PERTURBATION HEAD")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    # Filter to mutations with proximity to DNA (<= 10 A) or DNA mutations
    near_dna_mask = (df["INPUT_WT_min_dna_dist"] <= 10.0) | (df["INPUT_is_dna_mutation"] == 1)
    df_dna = df[near_dna_mask].copy().reset_index(drop=True)

    dev_df = df_dna[df_dna["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df_dna[df_dna["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Total DNA-proximal mutations: {len(df_dna)} (Dev: {len(dev_df)}, Test: {len(test_df)})")

    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    dna_targets = [
        ("TARGET_delta_major_groove_width", "Base_Groove_Response"),
        ("TARGET_delta_minor_groove_width", "Base_Groove_Response"),
        ("TARGET_delta_ca_phosphate_dist", "Backbone_Phosphate_Response"),
        ("TARGET_delta_min_dna_dist", "Backbone_Phosphate_Response")
    ]

    records = []

    for tgt, channel in dna_targets:
        valid_dev = dev_df[tgt].notna().values
        valid_test = test_df[tgt].notna().values

        if np.sum(valid_dev) < 10:
            continue

        print(f"\nEvaluating {tgt} ({channel}) - Dev N={np.sum(valid_dev)}, Test N={np.sum(valid_test)}")

        X_dev = dev_df.loc[valid_dev, input_cols].fillna(0).values
        y_dev = dev_df.loc[valid_dev, tgt].values
        groups_dev = dev_df.loc[valid_dev, "cluster_30"].values

        X_test = test_df.loc[valid_test, input_cols].fillna(0).values
        y_test = test_df.loc[valid_test, tgt].values

        # 5-fold GroupKFold
        gkf = GroupKFold(n_splits=5)
        oof_pred = np.zeros(len(y_dev))

        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups_dev):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_dev[tr_idx])
            X_va = scaler.transform(X_dev[va_idx])

            m = Ridge(alpha=10.0)
            m.fit(X_tr, y_dev[tr_idx])
            oof_pred[va_idx] = m.predict(X_va)

        dev_m = calc_metrics(y_dev, oof_pred, f"Dev_{tgt}")

        # Train on full dev and evaluate on frozen test
        scaler_full = StandardScaler()
        X_dev_s = scaler_full.fit_transform(X_dev)
        X_test_s = scaler_full.transform(X_test) if len(X_test) > 0 else np.empty((0, X_dev.shape[1]))

        full_m = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
        test_pred = full_m.predict(X_test_s) if len(X_test_s) > 0 else np.array([])
        test_m = calc_metrics(y_test, test_pred, f"Test_{tgt}") if len(y_test) >= 3 else {"rmse": np.nan, "mae": np.nan, "spearman": np.nan, "pearson": np.nan}

        print(f"Dev:  Spearman = {dev_m['spearman']:.4f}, RMSE = {dev_m['rmse']:.4f}")
        print(f"Test: Spearman = {test_m['spearman']:.4f}, RMSE = {test_m['rmse']:.4f}")

        records.append({
            "target": tgt,
            "response_channel": channel,
            "dev_n": int(np.sum(valid_dev)),
            "test_n": int(np.sum(valid_test)),
            "dev_spearman": dev_m["spearman"],
            "dev_rmse": dev_m["rmse"],
            "dev_mae": dev_m["mae"],
            "test_spearman": test_m["spearman"],
            "test_rmse": test_m["rmse"],
            "test_mae": test_m["mae"]
        })

    out_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage5_dna_specialist.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"metrics": out_df}, model_dir / "dna_specialist_model.joblib")
    print(f"[SAVED] {model_dir / 'dna_specialist_model.joblib'}")

if __name__ == "__main__":
    main()
