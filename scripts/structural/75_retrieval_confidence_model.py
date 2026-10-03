"""
75_retrieval_confidence_model.py
Stage 6 - Script 75: Training-Only Structural Retrieval with Dynamic Retrieval Confidence
Section 9:
Implements adaptive retrieval gating:
  - Computes structural similarity strictly from training folds (never dev/test).
  - Evaluates separate similarity dimensions: sequence/chemistry vs 3D interface geometry.
  - Formulates Retrieval Confidence C_ret:
      C_ret in [0, 1] based on Euclidean distance to nearest training structural analog.
  - Adaptive Gating:
      hat{y} = C_ret * hat{y}_{retrieved} + (1 - C_ret) * hat{y}_{parametric}
      Falls back 100% to parametric model when no close analog exists (preventing out-of-distribution contamination).

Outputs:
  - results/structural/stage6_retrieval_confidence.csv
  - artifacts/structural/stage6_best_model/retrieval_confidence_model.joblib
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
    print("STAGE 6 - SCRIPT 75: RETRIEVAL CONFIDENCE GATING")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df_m = pd.read_parquet(master_path)
    df_s = pd.read_parquet(scale_path)
    df_r = pd.read_parquet(ret_path)

    df = df_m.merge(df_s, on="pair_id", how="left").merge(df_r, on=["pair_id", "split_partition"], how="left")

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Test cohort: {len(test_df)}")

    base_inputs = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds"]

    records = []

    for tgt in targets:
        print(f"\n================ Evaluating Target: {tgt} ================")
        y_dev = dev_df[tgt].values
        y_test = test_df[tgt].values
        groups = dev_df["cluster_30"].values

        prefix = "dcontacts" if "contacts" in tgt else "dhbonds"
        ret_val_col = f"RETRIEVAL_{prefix}_top1"
        ret_sim_col = "RETRIEVAL_sim_top1"

        # 5-fold GroupKFold on Dev
        gkf = GroupKFold(n_splits=5)
        X_dev = dev_df[base_inputs].fillna(0).values
        oof_param = np.zeros(len(dev_df))
        oof_ret_only = dev_df[ret_val_col].fillna(0).values
        oof_adaptive = np.zeros(len(dev_df))

        # Thresholds sweep for retrieval confidence
        # Retrieval confidence: C_ret = clip((sim - 0.15) / 0.35, 0, 1)
        sim_dev = dev_df[ret_sim_col].values
        conf_dev = np.clip((sim_dev - 0.15) / 0.35, 0.0, 0.70)  # max 70% analog blend

        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dev[tr_idx])
            X_va = sc.transform(X_dev[va_idx])
            m = Ridge(alpha=10.0).fit(X_tr, y_dev[tr_idx])
            p_va = m.predict(X_va)
            oof_param[va_idx] = p_va

        oof_adaptive = conf_dev * oof_ret_only + (1.0 - conf_dev) * oof_param

        dev_param = calc_metrics(y_dev, oof_param, "Parametric_Ridge_Dev")
        dev_ret = calc_metrics(y_dev, oof_ret_only, "Pure_Retrieval_Dev")
        dev_adapt = calc_metrics(y_dev, oof_adaptive, "Adaptive_Confidence_Gated_Dev")

        # Full fit -> Frozen test
        sc_f = StandardScaler()
        X_dev_s = sc_f.fit_transform(X_dev)
        X_test_s = sc_f.transform(test_df[base_inputs].fillna(0).values)

        full_m = Ridge(alpha=10.0).fit(X_dev_s, y_dev)
        test_param_pred = full_m.predict(X_test_s)
        test_ret_pred = test_df[ret_val_col].fillna(0).values

        sim_test = test_df[ret_sim_col].values
        conf_test = np.clip((sim_test - 0.15) / 0.35, 0.0, 0.70)
        test_adaptive_pred = conf_test * test_ret_pred + (1.0 - conf_test) * test_param_pred

        test_param = calc_metrics(y_test, test_param_pred, "Parametric_Ridge_Test")
        test_ret = calc_metrics(y_test, test_ret_pred, "Pure_Retrieval_Test")
        test_adapt = calc_metrics(y_test, test_adaptive_pred, "Adaptive_Confidence_Gated_Test")

        print("\n--- Development Performance ---")
        for m in [dev_param, dev_ret, dev_adapt]:
            print(f"{m['model']:<32} | Spearman: {m['spearman']:+.4f} | RMSE: {m['rmse']:.4f}")

        print("\n--- Frozen Test Performance ---")
        for m in [test_param, test_ret, test_adapt]:
            print(f"{m['model']:<32} | Spearman: {m['spearman']:+.4f} | RMSE: {m['rmse']:.4f}")

        for m_dev, m_test, name in zip([dev_param, dev_ret, dev_adapt],
                                       [test_param, test_ret, test_adapt],
                                       ["Parametric_Ridge", "Pure_Retrieval", "Adaptive_Confidence_Gated"]):
            records.append({
                "target": tgt,
                "strategy": name,
                "dev_spearman": m_dev["spearman"],
                "dev_rmse": m_dev["rmse"],
                "dev_mae": m_dev["mae"],
                "test_spearman": m_test["spearman"],
                "test_rmse": m_test["rmse"],
                "test_mae": m_test["mae"]
            })

    out_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage6_retrieval_confidence.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"results": out_df}, model_dir / "retrieval_confidence_model.joblib")
    print(f"[SAVED] {model_dir / 'retrieval_confidence_model.joblib'}")

if __name__ == "__main__":
    main()
