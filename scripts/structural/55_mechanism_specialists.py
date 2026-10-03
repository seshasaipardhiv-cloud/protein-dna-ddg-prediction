"""
55_mechanism_specialists.py
Stage 5 - Script 55: Mechanism Specialist Models and Gated Mixture-of-Experts
Section 9 & 10:
Compares:
  - M0: Unified model (single shared estimator)
  - M1: Protein vs DNA routing (specialist heads)
  - M2: Protein/DNA + Mechanism routing (Mixture of Experts: hat{y} = sum_k P(k|X) hat{y}_k)

Evaluates on 5-fold GroupKFold by homology cluster on development data, then on frozen test.
Primary Targets: TARGET_delta_contacts, TARGET_delta_hbonds, TARGET_ca_displacement.

Outputs:
  - results/structural/stage5_specialists.csv
  - artifacts/structural/stage5_best_model/mechanism_specialists.joblib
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

def calc_metrics(y_true, y_pred, prefix=""):
    mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(yt) < 3:
        return {f"{prefix}_rmse": np.nan, f"{prefix}_mae": np.nan, f"{prefix}_spearman": np.nan, f"{prefix}_pearson": np.nan}
    rmse = np.sqrt(mean_squared_error(yt, yp))
    mae = mean_absolute_error(yt, yp)
    sp, _ = spearmanr(yt, yp)
    pe, _ = pearsonr(yt, yp)
    return {
        f"{prefix}_rmse": rmse,
        f"{prefix}_mae": mae,
        f"{prefix}_spearman": sp,
        f"{prefix}_pearson": pe
    }

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 55: MECHANISM SPECIALIST ROUTING & MOE")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    # Load clusterer to obtain P(k|X)
    clusterer_pkg = joblib.load("artifacts/structural/stage5_best_model/mechanism_clusterer.joblib")
    c_scaler = clusterer_pkg["scaler"]
    c_gmm = clusterer_pkg["clusterer"]
    c_features = clusterer_pkg["features"]

    # Compute mechanism probabilities for all rows
    X_c = c_scaler.transform(df[c_features].fillna(0).values)
    mech_probs = c_gmm.predict_proba(X_c)  # (N, 5)
    for k in range(5):
        df[f"PROB_mech_{k}"] = mech_probs[:, k]

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Frozen Test: {len(test_df)}")

    # Feature columns: strictly INPUT_ features
    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    for col in input_cols:
        assert not col.startswith("TARGET_"), f"Target leakage in {col}"

    print(f"Total inference input features: {len(input_cols)}")

    targets = ["TARGET_delta_contacts", "TARGET_delta_hbonds", "TARGET_ca_displacement"]
    results = []

    for tgt in targets:
        print(f"\n--- Evaluating Target: {tgt} ---")
        y_dev = dev_df[tgt].values
        y_test = test_df[tgt].values
        groups = dev_df["cluster_30"].values
        is_dna_dev = dev_df["INPUT_is_dna_mutation"].values
        is_dna_test = test_df["INPUT_is_dna_mutation"].values
        probs_dev = dev_df[[f"PROB_mech_{k}" for k in range(5)]].values
        probs_test = test_df[[f"PROB_mech_{k}" for k in range(5)]].values

        # Only evaluate on rows where target is not NaN
        valid_dev = ~np.isnan(y_dev)
        valid_test = ~np.isnan(y_test)

        X_dev_mat = dev_df[input_cols].fillna(0).values
        X_test_mat = test_df[input_cols].fillna(0).values

        gkf = GroupKFold(n_splits=5)

        # OOF arrays
        oof_m0 = np.full(len(dev_df), np.nan)
        oof_m1 = np.full(len(dev_df), np.nan)
        oof_m2 = np.full(len(dev_df), np.nan)

        for train_idx, val_idx in gkf.split(X_dev_mat[valid_dev], y_dev[valid_dev], groups=groups[valid_dev]):
            actual_tr = np.where(valid_dev)[0][train_idx]
            actual_va = np.where(valid_dev)[0][val_idx]

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_dev_mat[actual_tr])
            X_va = scaler.transform(X_dev_mat[actual_va])

            y_tr = y_dev[actual_tr]
            y_va = y_dev[actual_va]

            # M0: Unified Model
            m0 = Ridge(alpha=10.0)
            m0.fit(X_tr, y_tr)
            oof_m0[actual_va] = m0.predict(X_va)

            # M1: Protein vs DNA routing
            pred_m1 = np.zeros(len(actual_va))
            dna_tr = (is_dna_dev[actual_tr] == 1)
            prot_tr = ~dna_tr
            dna_va = (is_dna_dev[actual_va] == 1)
            prot_va = ~dna_va

            m1_prot = Ridge(alpha=10.0)
            m1_prot.fit(X_tr[prot_tr], y_tr[prot_tr])
            if np.sum(prot_va) > 0:
                pred_m1[prot_va] = m1_prot.predict(X_va[prot_va])

            if np.sum(dna_tr) >= 5:
                m1_dna = Ridge(alpha=10.0)
                m1_dna.fit(X_tr[dna_tr], y_tr[dna_tr])
                if np.sum(dna_va) > 0:
                    pred_m1[dna_va] = m1_dna.predict(X_va[dna_va])
            else:
                if np.sum(dna_va) > 0:
                    pred_m1[dna_va] = m1_prot.predict(X_va[dna_va])

            oof_m1[actual_va] = pred_m1

            # M2: Protein/DNA + Mechanism MoE routing
            # Train 5 mechanism specialists on weighted samples
            pred_m2 = np.zeros(len(actual_va))
            va_weights = probs_dev[actual_va]  # (n_va, 5)

            for k in range(5):
                w_tr = probs_dev[actual_tr, k]
                # Soft weighted ridge
                if np.sum(w_tr > 0.05) >= 5:
                    spec_k = Ridge(alpha=10.0)
                    spec_k.fit(X_tr, y_tr, sample_weight=w_tr + 1e-4)
                    pred_k = spec_k.predict(X_va)
                    pred_m2 += va_weights[:, k] * pred_k
                else:
                    pred_m2 += va_weights[:, k] * m0.predict(X_va)

            oof_m2[actual_va] = pred_m2

        # Dev metrics
        dev_m0 = calc_metrics(y_dev, oof_m0, "dev_m0_unified")
        dev_m1 = calc_metrics(y_dev, oof_m1, "dev_m1_p_dna")
        dev_m2 = calc_metrics(y_dev, oof_m2, "dev_m2_moe")

        print(f"Dev M0 (Unified):       Spearman={dev_m0['dev_m0_unified_spearman']:.4f}, RMSE={dev_m0['dev_m0_unified_rmse']:.4f}")
        print(f"Dev M1 (Protein/DNA):   Spearman={dev_m1['dev_m1_p_dna_spearman']:.4f}, RMSE={dev_m1['dev_m1_p_dna_rmse']:.4f}")
        print(f"Dev M2 (Mechanism MoE): Spearman={dev_m2['dev_m2_moe_spearman']:.4f}, RMSE={dev_m2['dev_m2_moe_rmse']:.4f}")

        # Train on full dev and evaluate on frozen test
        scaler_full = StandardScaler()
        X_dev_s = scaler_full.fit_transform(X_dev_mat[valid_dev])
        X_test_s = scaler_full.transform(X_test_mat)

        y_dev_valid = y_dev[valid_dev]
        is_dna_valid = is_dna_dev[valid_dev]
        probs_valid = probs_dev[valid_dev]

        # Full M0
        full_m0 = Ridge(alpha=10.0).fit(X_dev_s, y_dev_valid)
        test_pred_m0 = full_m0.predict(X_test_s)

        # Full M1
        full_m1_prot = Ridge(alpha=10.0).fit(X_dev_s[is_dna_valid == 0], y_dev_valid[is_dna_valid == 0])
        test_pred_m1 = np.zeros(len(test_df))
        test_dna_mask = (is_dna_test == 1)
        test_pred_m1[~test_dna_mask] = full_m1_prot.predict(X_test_s[~test_dna_mask])
        if np.sum(is_dna_valid == 1) >= 5:
            full_m1_dna = Ridge(alpha=10.0).fit(X_dev_s[is_dna_valid == 1], y_dev_valid[is_dna_valid == 1])
            if np.sum(test_dna_mask) > 0:
                test_pred_m1[test_dna_mask] = full_m1_dna.predict(X_test_s[test_dna_mask])
        else:
            if np.sum(test_dna_mask) > 0:
                test_pred_m1[test_dna_mask] = full_m1_prot.predict(X_test_s[test_dna_mask])

        # Full M2 (Mechanism MoE)
        test_pred_m2 = np.zeros(len(test_df))
        for k in range(5):
            w = probs_valid[:, k]
            if np.sum(w > 0.05) >= 5:
                spec = Ridge(alpha=10.0).fit(X_dev_s, y_dev_valid, sample_weight=w + 1e-4)
                test_pred_m2 += probs_test[:, k] * spec.predict(X_test_s)
            else:
                test_pred_m2 += probs_test[:, k] * full_m0.predict(X_test_s)

        test_m0 = calc_metrics(y_test, test_pred_m0, "test_m0_unified")
        test_m1 = calc_metrics(y_test, test_pred_m1, "test_m1_p_dna")
        test_m2 = calc_metrics(y_test, test_pred_m2, "test_m2_moe")

        print(f"Test M0 (Unified):       Spearman={test_m0['test_m0_unified_spearman']:.4f}, RMSE={test_m0['test_m0_unified_rmse']:.4f}")
        print(f"Test M1 (Protein/DNA):   Spearman={test_m1['test_m1_p_dna_spearman']:.4f}, RMSE={test_m1['test_m1_p_dna_rmse']:.4f}")
        print(f"Test M2 (Mechanism MoE): Spearman={test_m2['test_m2_moe_spearman']:.4f}, RMSE={test_m2['test_m2_moe_rmse']:.4f}")

        results.append({
            "target": tgt,
            **dev_m0, **dev_m1, **dev_m2,
            **test_m0, **test_m1, **test_m2
        })

    res_df = pd.DataFrame(results)
    out_csv = Path("results/structural/stage5_specialists.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    res_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"results": res_df}, model_dir / "mechanism_specialists.joblib")
    print(f"[SAVED] {model_dir / 'mechanism_specialists.joblib'}")

if __name__ == "__main__":
    main()
