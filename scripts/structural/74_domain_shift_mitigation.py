"""
74_domain_shift_mitigation.py
Stage 6 - Script 74: Domain-Shift Mitigation via Invariant Features & Scale Normalization
Section 8:
Mitigates the extreme 0.9724 train-vs-test domain shift:
  D0: Unmitigated Raw Features (Baseline)
  D1: Relative Interface Scaling (normalize contact counts by total complex contacts)
  D2: Hierarchical Macro-Scale Normalization (predict complex scale strictly from WT interface capacity)
  D3: Domain-Density Inverse Reweighting on Training Samples
  D4: Full Combined Domain-Mitigated Model (D1 + D2 + D3)

Evaluates on 5-fold GroupKFold by complex on development data, then on Frozen Test.
Primary Targets: TARGET_delta_contacts, TARGET_delta_hbonds.

Outputs:
  - results/structural/stage6_domain_shift_mitigation.csv
  - artifacts/structural/stage6_best_model/domain_mitigation_model.joblib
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
from scipy.spatial.distance import cdist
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
    print("STAGE 6 - SCRIPT 74: DOMAIN-SHIFT MITIGATION PIPELINE")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    scale_path = Path("data/structural/stage6_multiscale_features.parquet")

    df_m = pd.read_parquet(master_path)
    df_s = pd.read_parquet(scale_path)
    df = df_m.merge(df_s, on="pair_id", how="left")

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Test cohort: {len(test_df)}")

    base_inputs = [c for c in dev_df.columns if c.startswith("INPUT_")]
    targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds"]

    # Construct Relative Interface Normalized Features (D1)
    for d in [dev_df, test_df]:
        tot_c = np.maximum(d["INPUT_WT_contacts_total"].values, 1.0)
        tot_hb = np.maximum(d["INPUT_WT_hbonds_total"].values, 1.0)
        d["INPUT_REL_mut_site_contacts_ratio"] = d["INPUT_WT_mut_site_contacts"] / tot_c
        d["INPUT_REL_mut_site_hbonds_ratio"] = d["INPUT_WT_mut_site_hbonds"] / tot_hb
        d["INPUT_REL_vol_ratio"] = d["INPUT_MUT_delta_vol"] / np.maximum(d["INPUT_MUT_wt_vol"].values, 50.0)

    rel_inputs = base_inputs + ["INPUT_REL_mut_site_contacts_ratio", "INPUT_REL_mut_site_hbonds_ratio", "INPUT_REL_vol_ratio"]

    records = []

    for tgt in targets:
        print(f"\n================ Evaluating Target: {tgt} ================")
        y_dev = dev_df[tgt].values
        y_test = test_df[tgt].values
        groups = dev_df["cluster_30"].values

        # 1. D0: Unmitigated Raw Baseline
        X_d0_dev = dev_df[base_inputs].fillna(0).values
        X_d0_test = test_df[base_inputs].fillna(0).values

        gkf = GroupKFold(n_splits=5)
        oof_d0 = np.zeros(len(dev_df))
        oof_d1 = np.zeros(len(dev_df))
        oof_d2 = np.zeros(len(dev_df))
        oof_d4 = np.zeros(len(dev_df))

        # Sample density weights for D3/D4
        # Inverse distance to 10th neighbor in feature space (downweight over-represented clusters)
        sc_weight = StandardScaler()
        X_w = sc_weight.fit_transform(X_d0_dev)
        pw_dists = cdist(X_w, X_w)
        k10_dists = np.sort(pw_dists, axis=1)[:, 10]
        sample_weights = np.clip(k10_dists / np.mean(k10_dists), 0.2, 5.0)

        for tr_idx, va_idx in gkf.split(X_d0_dev, y_dev, groups=groups):
            # D0
            sc0 = StandardScaler()
            X0_tr = sc0.fit_transform(X_d0_dev[tr_idx])
            X0_va = sc0.transform(X_d0_dev[va_idx])
            m0 = Ridge(alpha=10.0).fit(X0_tr, y_dev[tr_idx])
            oof_d0[va_idx] = m0.predict(X0_va)

            # D1: Relative features
            sc1 = StandardScaler()
            X1_tr = sc1.fit_transform(dev_df.iloc[tr_idx][rel_inputs].fillna(0).values)
            X1_va = sc1.transform(dev_df.iloc[va_idx][rel_inputs].fillna(0).values)
            m1 = Ridge(alpha=10.0).fit(X1_tr, y_dev[tr_idx])
            oof_d1[va_idx] = m1.predict(X1_va)

            # D2: Complex-scale normalized
            scale_factor_tr = np.log1p(dev_df.iloc[tr_idx]["INPUT_WT_contacts_total"].values)
            scale_factor_va = np.log1p(dev_df.iloc[va_idx]["INPUT_WT_contacts_total"].values)
            y_scaled_tr = y_dev[tr_idx] / (scale_factor_tr + 1e-4)

            m2 = Ridge(alpha=10.0).fit(X0_tr, y_scaled_tr)
            oof_d2[va_idx] = m2.predict(X0_va) * (scale_factor_va + 1e-4)

            # D4: Full Combined (Relative + Density Weights + Scale Normalization)
            m4 = Ridge(alpha=10.0).fit(X1_tr, y_scaled_tr, sample_weight=sample_weights[tr_idx])
            oof_d4[va_idx] = m4.predict(X1_va) * (scale_factor_va + 1e-4)

        dev_d0 = calc_metrics(y_dev, oof_d0, "D0_Raw_Baseline_Dev")
        dev_d1 = calc_metrics(y_dev, oof_d1, "D1_Relative_Scaling_Dev")
        dev_d2 = calc_metrics(y_dev, oof_d2, "D2_Macro_Scale_Dev")
        dev_d4 = calc_metrics(y_dev, oof_d4, "D4_Full_Mitigated_Dev")

        # Full fit -> Frozen test
        # D0
        sc0_f = StandardScaler()
        X0_tr_f = sc0_f.fit_transform(X_d0_dev)
        X0_te_f = sc0_f.transform(X_d0_test)
        test_pred_d0 = Ridge(alpha=10.0).fit(X0_tr_f, y_dev).predict(X0_te_f)
        test_d0 = calc_metrics(y_test, test_pred_d0, "D0_Raw_Baseline_Test")

        # D1
        sc1_f = StandardScaler()
        X1_tr_f = sc1_f.fit_transform(dev_df[rel_inputs].fillna(0).values)
        X1_te_f = sc1_f.transform(test_df[rel_inputs].fillna(0).values)
        test_pred_d1 = Ridge(alpha=10.0).fit(X1_tr_f, y_dev).predict(X1_te_f)
        test_d1 = calc_metrics(y_test, test_pred_d1, "D1_Relative_Scaling_Test")

        # D2
        sc_f_dev = np.log1p(dev_df["INPUT_WT_contacts_total"].values)
        sc_f_test = np.log1p(test_df["INPUT_WT_contacts_total"].values)
        y_sc_dev = y_dev / (sc_f_dev + 1e-4)
        m2_f = Ridge(alpha=10.0).fit(X0_tr_f, y_sc_dev)
        test_pred_d2 = m2_f.predict(X0_te_f) * (sc_f_test + 1e-4)
        test_d2 = calc_metrics(y_test, test_pred_d2, "D2_Macro_Scale_Test")

        # D4
        m4_f = Ridge(alpha=10.0).fit(X1_tr_f, y_sc_dev, sample_weight=sample_weights)
        test_pred_d4 = m4_f.predict(X1_te_f) * (sc_f_test + 1e-4)
        test_d4 = calc_metrics(y_test, test_pred_d4, "D4_Full_Mitigated_Test")

        print("\n--- Development Performance ---")
        for m in [dev_d0, dev_d1, dev_d2, dev_d4]:
            print(f"{m['model']:<28} | Spearman: {m['spearman']:+.4f} | RMSE: {m['rmse']:.4f}")

        print("\n--- Frozen Test Performance ---")
        for m in [test_d0, test_d1, test_d2, test_d4]:
            print(f"{m['model']:<28} | Spearman: {m['spearman']:+.4f} | RMSE: {m['rmse']:.4f}")

        for m_dev, m_test, name in zip([dev_d0, dev_d1, dev_d2, dev_d4],
                                       [test_d0, test_d1, test_d2, test_d4],
                                       ["D0_Raw_Baseline", "D1_Relative_Scaling", "D2_Macro_Scale", "D4_Full_Mitigated"]):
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
    out_csv = Path("results/structural/stage6_domain_shift_mitigation.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage6_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"results": out_df}, model_dir / "domain_mitigation_model.joblib")
    print(f"[SAVED] {model_dir / 'domain_mitigation_model.joblib'}")

if __name__ == "__main__":
    main()
