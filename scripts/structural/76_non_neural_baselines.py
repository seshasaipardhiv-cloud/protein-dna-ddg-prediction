"""
76_non_neural_baselines.py
Stage 6 - Script 76: Comprehensive Non-Neural Baseline Battery
Section 10:
Evaluates 9 rigorous non-neural baselines across development and frozen test sets:
  B1: No-Change Baseline (predicts 0.0 for all deltas)
  B2: Mutation-Shell Mean Baseline (mean of samples in same packing shell)
  B3: Complex-Normalized Mean Baseline (mean adjusted by WT contact count)
  B4: Distance-Decay Baseline (predicted response decays inversely with min DNA distance)
  B5: Nearest-Neighbor Structural Retrieval (pure top-1 analog)
  B6: Mechanism-Class Mean Baseline (mean of training mechanism cluster)
  B7: Protein / DNA Specialist Linear Baseline
  B8: Regularized Ridge on All Engineered Multiscale Features
  B9: Gradient Boosting Regressor (Tree-based model on engineered features)

Outputs:
  - results/structural/stage6_non_neural_baselines.csv
  - artifacts/structural/stage6_best_model/non_neural_baselines.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold
import joblib

def calc_metrics(y_true, y_pred, name=""):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3 or len(np.unique(yp)) <= 1:
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        return {"model": name, "rmse": rmse, "mae": mae, "spearman": 0.0, "pearson": 0.0}
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {"model": name, "rmse": rmse, "mae": mae, "spearman": sp, "pearson": pe}

def main():
    print("======================================================================")
    print("STAGE 6 - SCRIPT 76: 9 NON-NEURAL CLASSICAL BASELINES")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")
    ret_path = Path("data/structural/stage5_retrieval_features.parquet")

    df = pd.read_parquet(master_path).merge(pd.read_parquet(scale_path), on="pair_id", how="left").merge(pd.read_parquet(ret_path), on=["pair_id", "split_partition"], how="left")

    # Load mechanism clusterer
    c_pkg = joblib.load("artifacts/structural/stage5_best_model/mechanism_clusterer.joblib")
    c_feats = c_pkg["features"]
    c_gmm = c_pkg["clusterer"]
    c_scaler = c_pkg["scaler"]

    X_c = c_scaler.transform(df[c_feats].fillna(0).values)
    df["mech_cluster"] = c_gmm.predict(X_c)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds"]
    all_baseline_results = []

    for tgt in targets:
        print(f"\n================ Target: {tgt} ================")
        y_dev = dev_df[tgt].values
        y_test = test_df[tgt].values
        groups = dev_df["cluster_30"].values
        prefix = "dcontacts" if "contacts" in tgt else "dhbonds"

        # B1: No-Change Baseline
        b1_dev = calc_metrics(y_dev, np.zeros_like(y_dev), "B1_No_Change_Dev")
        b1_test = calc_metrics(y_test, np.zeros_like(y_test), "B1_No_Change_Test")

        # B2: Mutation-Shell Mean Baseline (binned by local packing 8A)
        pack_bins = pd.qcut(dev_df["INPUT_MECH_local_packing_8A"].fillna(0), q=5, duplicates="drop")
        shell_means = dev_df.groupby(pack_bins, observed=False)[tgt].mean().to_dict()
        b2_pred_dev = dev_df["INPUT_MECH_local_packing_8A"].apply(lambda x: [v for k, v in shell_means.items() if x in k][0] if len([v for k, v in shell_means.items() if x in k]) > 0 else np.mean(y_dev)).values
        b2_pred_test = test_df["INPUT_MECH_local_packing_8A"].apply(lambda x: [v for k, v in shell_means.items() if x in k][0] if len([v for k, v in shell_means.items() if x in k]) > 0 else np.mean(y_dev)).values

        b2_dev = calc_metrics(y_dev, b2_pred_dev, "B2_Mutation_Shell_Mean_Dev")
        b2_test = calc_metrics(y_test, b2_pred_test, "B2_Mutation_Shell_Mean_Test")

        # B3: Complex-Normalized Mean Baseline
        scale_dev = np.log1p(dev_df["INPUT_WT_contacts_total"].values)
        scale_test = np.log1p(test_df["INPUT_WT_contacts_total"].values)
        unit_rate = np.mean(y_dev / (scale_dev + 1e-4))
        b3_dev = calc_metrics(y_dev, unit_rate * scale_dev, "B3_Complex_Normalized_Mean_Dev")
        b3_test = calc_metrics(y_test, unit_rate * scale_test, "B3_Complex_Normalized_Mean_Test")

        # B4: Distance-Decay Baseline
        dist_decay_dev = np.exp(-dev_df["INPUT_WT_min_dna_dist"].fillna(15.0).values / 8.0)
        dist_decay_test = np.exp(-test_df["INPUT_WT_min_dna_dist"].fillna(15.0).values / 8.0)
        decay_factor = np.mean(y_dev) * dist_decay_dev
        decay_factor_test = np.mean(y_dev) * dist_decay_test
        b4_dev = calc_metrics(y_dev, decay_factor, "B4_Distance_Decay_Baseline_Dev")
        b4_test = calc_metrics(y_test, decay_factor_test, "B4_Distance_Decay_Baseline_Test")

        # B5: Nearest-Neighbor Structural Retrieval
        b5_dev = calc_metrics(y_dev, dev_df[f"RETRIEVAL_{prefix}_top1"].fillna(0).values, "B5_Nearest_Neighbor_Retrieval_Dev")
        b5_test = calc_metrics(y_test, test_df[f"RETRIEVAL_{prefix}_top1"].fillna(0).values, "B5_Nearest_Neighbor_Retrieval_Test")

        # B6: Mechanism-Class Mean Baseline
        mech_means = dev_df.groupby("mech_cluster")[tgt].mean().to_dict()
        b6_pred_dev = dev_df["mech_cluster"].map(mech_means).fillna(np.mean(y_dev)).values
        b6_pred_test = test_df["mech_cluster"].map(mech_means).fillna(np.mean(y_dev)).values
        b6_dev = calc_metrics(y_dev, b6_pred_dev, "B6_Mechanism_Class_Mean_Dev")
        b6_test = calc_metrics(y_test, b6_pred_test, "B6_Mechanism_Class_Mean_Test")

        # B7: Protein / DNA Specialist Linear Baseline
        gkf = GroupKFold(n_splits=5)
        X_dev = dev_df[input_cols].fillna(0).values
        is_dna_dev = dev_df["INPUT_is_dna_mutation"].values
        is_dna_test = test_df["INPUT_is_dna_mutation"].values
        b7_pred_dev = np.zeros(len(dev_df))

        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dev[tr_idx])
            X_va = sc.transform(X_dev[va_idx])
            p_mask_tr = (is_dna_dev[tr_idx] == 0)
            d_mask_tr = (is_dna_dev[tr_idx] == 1)
            p_mask_va = (is_dna_dev[va_idx] == 0)
            d_mask_va = (is_dna_dev[va_idx] == 1)

            mp = Ridge(alpha=10.0).fit(X_tr[p_mask_tr], y_dev[tr_idx][p_mask_tr])
            if np.sum(p_mask_va) > 0:
                b7_pred_dev[va_idx[p_mask_va]] = mp.predict(X_va[p_mask_va])
            if np.sum(d_mask_tr) >= 5 and np.sum(d_mask_va) > 0:
                md = Ridge(alpha=10.0).fit(X_tr[d_mask_tr], y_dev[tr_idx][d_mask_tr])
                b7_pred_dev[va_idx[d_mask_va]] = md.predict(X_va[d_mask_va])
            elif np.sum(d_mask_va) > 0:
                b7_pred_dev[va_idx[d_mask_va]] = mp.predict(X_va[d_mask_va])

        b7_dev = calc_metrics(y_dev, b7_pred_dev, "B7_Specialist_Linear_Dev")

        # Full fit for B7 test
        sc_f = StandardScaler()
        X_dev_s = sc_f.fit_transform(X_dev)
        X_test_s = sc_f.transform(test_df[input_cols].fillna(0).values)
        full_mp = Ridge(alpha=10.0).fit(X_dev_s[is_dna_dev == 0], y_dev[is_dna_dev == 0])
        b7_pred_test = full_mp.predict(X_test_s)
        b7_test = calc_metrics(y_test, b7_pred_test, "B7_Specialist_Linear_Test")

        # B8: Regularized Ridge on All Features
        b8_pred_dev = np.zeros(len(dev_df))
        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups):
            sc = StandardScaler()
            X_tr = sc.fit_transform(X_dev[tr_idx])
            X_va = sc.transform(X_dev[va_idx])
            b8_pred_dev[va_idx] = Ridge(alpha=10.0).fit(X_tr, y_dev[tr_idx]).predict(X_va)
        b8_dev = calc_metrics(y_dev, b8_pred_dev, "B8_Ridge_Multiscale_Dev")
        b8_pred_test = Ridge(alpha=10.0).fit(X_dev_s, y_dev).predict(X_test_s)
        b8_test = calc_metrics(y_test, b8_pred_test, "B8_Ridge_Multiscale_Test")

        # B9: Gradient Boosting Regressor (Tree-based)
        b9_pred_dev = np.zeros(len(dev_df))
        for tr_idx, va_idx in gkf.split(X_dev, y_dev, groups=groups):
            gb = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42)
            gb.fit(X_dev[tr_idx], y_dev[tr_idx])
            b9_pred_dev[va_idx] = gb.predict(X_dev[va_idx])
        b9_dev = calc_metrics(y_dev, b9_pred_dev, "B9_GBDT_Tree_Dev")
        gb_full = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42).fit(X_dev, y_dev)
        b9_pred_test = gb_full.predict(test_df[input_cols].fillna(0).values)
        b9_test = calc_metrics(y_test, b9_pred_test, "B9_GBDT_Tree_Test")

        baselines = [
            ("B1_No_Change", b1_dev, b1_test),
            ("B2_Mutation_Shell_Mean", b2_dev, b2_test),
            ("B3_Complex_Normalized_Mean", b3_dev, b3_test),
            ("B4_Distance_Decay", b4_dev, b4_test),
            ("B5_Nearest_Neighbor_Retrieval", b5_dev, b5_test),
            ("B6_Mechanism_Class_Mean", b6_dev, b6_test),
            ("B7_Specialist_Linear", b7_dev, b7_test),
            ("B8_Ridge_Multiscale", b8_dev, b8_test),
            ("B9_GBDT_Tree", b9_dev, b9_test),
        ]

        print(f"\n--- Baseline Performance Summary for {tgt} ---")
        for b_name, b_dev, b_te in baselines:
            print(f"{b_name:<30} | Dev Sp: {b_dev['spearman']:+.4f} (RMSE: {b_dev['rmse']:.2f}) | Test Sp: {b_te['spearman']:+.4f} (RMSE: {b_te['rmse']:.2f})")
            all_baseline_results.append({
                "target": tgt,
                "baseline_id": b_name,
                "dev_spearman": b_dev["spearman"],
                "dev_rmse": b_dev["rmse"],
                "dev_mae": b_dev["mae"],
                "test_spearman": b_te["spearman"],
                "test_rmse": b_te["rmse"],
                "test_mae": b_te["mae"],
            })

    out_df = pd.DataFrame(all_baseline_results)
    out_csv = Path("results/structural/stage6_non_neural_baselines.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"baselines": out_df}, model_dir / "non_neural_baselines.joblib")
    print(f"[SAVED] {model_dir / 'non_neural_baselines.joblib'}")

if __name__ == "__main__":
    main()
