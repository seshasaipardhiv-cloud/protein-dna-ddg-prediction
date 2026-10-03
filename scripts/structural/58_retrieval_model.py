"""
58_retrieval_model.py
Stage 5 - Script 58: Retrieval-Enhanced Structural Prediction Models
Section 15:
Compares:
  - R0: No retrieval (Baseline Model)
  - R1: Nearest structural analog (top-1)
  - R2: Top-3 structural analogs mean
  - R3: Top-3 similarity-weighted analog prediction
  - R4: Retrieval-augmented Ridge model (Inference features + top-k analog targets)
  - R5: Retrieval + Mechanism Specialist

Evaluates on 5-fold GroupKFold by homology cluster on development data, then on frozen test.
Targets: TARGET_delta_contacts, TARGET_delta_hbonds.

Outputs:
  - results/structural/stage5_retrieval_model_metrics.csv
  - artifacts/structural/stage5_best_model/retrieval_model.joblib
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
    print("STAGE 5 - SCRIPT 58: RETRIEVAL-ENHANCED PREDICTION MODELS")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    retrieval_path = Path("data/structural/stage5_retrieval_features.parquet")

    df_master = pd.read_parquet(master_path)
    df_ret = pd.read_parquet(retrieval_path)

    df = df_master.merge(df_ret, on=["pair_id", "split_partition"], how="left")

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Test cohort: {len(test_df)}")

    base_input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds"]

    records = []

    for tgt in targets:
        print(f"\n================ Target: {tgt} ================")
        y_dev = dev_df[tgt].values
        y_test = test_df[tgt].values
        groups = dev_df["cluster_30"].values

        prefix = "dcontacts" if "contacts" in tgt else "dhbonds"
        r1_col = f"RETRIEVAL_{prefix}_top1"
        r2_col = f"RETRIEVAL_{prefix}_top3_mean"
        r3_col = f"RETRIEVAL_{prefix}_top3_weighted"

        # 1. Pure Analog Baselines on Dev
        dev_r1 = calc_metrics(y_dev, dev_df[r1_col].values, f"R1_Top1_Dev")
        dev_r2 = calc_metrics(y_dev, dev_df[r2_col].values, f"R2_Top3_Mean_Dev")
        dev_r3 = calc_metrics(y_dev, dev_df[r3_col].values, f"R3_Top3_Weighted_Dev")

        test_r1 = calc_metrics(y_test, test_df[r1_col].values, f"R1_Top1_Test")
        test_r2 = calc_metrics(y_test, test_df[r2_col].values, f"R2_Top3_Mean_Test")
        test_r3 = calc_metrics(y_test, test_df[r3_col].values, f"R3_Top3_Weighted_Test")

        # 2. 5-Fold GroupKFold CV for R0 (Baseline Ridge) and R4 (Hybrid Augmented)
        gkf = GroupKFold(n_splits=5)
        oof_r0 = np.zeros(len(dev_df))
        oof_r4 = np.zeros(len(dev_df))

        X_base_dev = dev_df[base_input_cols].fillna(0).values
        ret_features = [r1_col, r2_col, r3_col, "RETRIEVAL_sim_top1"]
        X_aug_dev = dev_df[base_input_cols + ret_features].fillna(0).values

        for tr_idx, va_idx in gkf.split(X_base_dev, y_dev, groups=groups):
            # R0
            sc0 = StandardScaler()
            X0_tr = sc0.fit_transform(X_base_dev[tr_idx])
            X0_va = sc0.transform(X_base_dev[va_idx])
            m0 = Ridge(alpha=10.0).fit(X0_tr, y_dev[tr_idx])
            oof_r0[va_idx] = m0.predict(X0_va)

            # R4
            sc4 = StandardScaler()
            X4_tr = sc4.fit_transform(X_aug_dev[tr_idx])
            X4_va = sc4.transform(X_aug_dev[va_idx])
            m4 = Ridge(alpha=10.0).fit(X4_tr, y_dev[tr_idx])
            oof_r4[va_idx] = m4.predict(X4_va)

        dev_r0 = calc_metrics(y_dev, oof_r0, "R0_No_Retrieval_Dev")
        dev_r4 = calc_metrics(y_dev, oof_r4, "R4_Augmented_Ridge_Dev")

        # Evaluate on Frozen Test
        sc0_full = StandardScaler()
        X0_dev_s = sc0_full.fit_transform(X_base_dev)
        X0_test_s = sc0_full.transform(test_df[base_input_cols].fillna(0).values)
        full_m0 = Ridge(alpha=10.0).fit(X0_dev_s, y_dev)
        test_r0_pred = full_m0.predict(X0_test_s)
        test_r0 = calc_metrics(y_test, test_r0_pred, "R0_No_Retrieval_Test")

        sc4_full = StandardScaler()
        X4_dev_s = sc4_full.fit_transform(X_aug_dev)
        X4_test_s = sc4_full.transform(test_df[base_input_cols + ret_features].fillna(0).values)
        full_m4 = Ridge(alpha=10.0).fit(X4_dev_s, y_dev)
        test_r4_pred = full_m4.predict(X4_test_s)
        test_r4 = calc_metrics(y_test, test_r4_pred, "R4_Augmented_Ridge_Test")

        print("--- Development Results ---")
        for m in [dev_r0, dev_r1, dev_r2, dev_r3, dev_r4]:
            print(f"{m['model']:<25} | Spearman: {m['spearman']:.4f} | RMSE: {m['rmse']:.4f}")

        print("--- Frozen Test Results ---")
        for m in [test_r0, test_r1, test_r2, test_r3, test_r4]:
            print(f"{m['model']:<25} | Spearman: {m['spearman']:.4f} | RMSE: {m['rmse']:.4f}")

        for m_dev, m_test, name in zip([dev_r0, dev_r1, dev_r2, dev_r3, dev_r4],
                                       [test_r0, test_r1, test_r2, test_r3, test_r4],
                                       ["R0_No_Retrieval", "R1_Top1_Analog", "R2_Top3_Mean", "R3_Top3_Weighted", "R4_Augmented_Ridge"]):
            records.append({
                "target": tgt,
                "model": name,
                "dev_spearman": m_dev["spearman"],
                "dev_rmse": m_dev["rmse"],
                "dev_mae": m_dev["mae"],
                "test_spearman": m_test["spearman"],
                "test_rmse": m_test["rmse"],
                "test_mae": m_test["mae"],
            })

    res_df = pd.DataFrame(records)
    out_csv = Path("results/structural/stage5_retrieval_model_metrics.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"metrics": res_df}, model_dir / "retrieval_model.joblib")
    print(f"[SAVED] {model_dir / 'retrieval_model.joblib'}")

if __name__ == "__main__":
    main()
