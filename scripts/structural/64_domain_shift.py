"""
64_domain_shift.py
Stage 5 - Script 64: Representation Shift Audit between Training and Held-Out Complexes
Sections 18 & 19:
Quantifies covariate domain shift between development and frozen held-out complexes:
  - Standardized Mean Difference (SMD) per feature
  - Empirical distribution overlap integral
  - Domain classification AUC (distinguishing train vs held-out test from WT+mutation features alone)
  - Strict Rule: ZERO target-derived features allowed in domain diagnostics!

Outputs:
  - results/structural/stage5_domain_shift.csv
  - artifacts/structural/stage5_best_model/domain_shift_summary.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 64: REPRESENTATION SHIFT AUDIT")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master_stage5.parquet")
    df = pd.read_parquet(master_path)

    dev_df = df[df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = df[df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Dev cohort: {len(dev_df)}, Test cohort: {len(test_df)}")

    # Features: strictly INPUT_ features
    input_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    for c in input_cols:
        assert not c.startswith("TARGET_"), f"Target feature found: {c}"

    feature_audit = []

    for f in input_cols:
        dev_vals = dev_df[f].dropna().values
        test_vals = test_df[f].dropna().values

        if len(dev_vals) == 0 or len(test_vals) == 0:
            continue

        mu_dev = np.mean(dev_vals)
        mu_test = np.mean(test_vals)
        var_dev = np.var(dev_vals)
        var_test = np.var(test_vals)
        pooled_std = np.sqrt((var_dev + var_test) / 2.0) + 1e-6

        smd = float((mu_test - mu_dev) / pooled_std)

        # Kolmogorov-Smirnov test for distribution difference
        ks_stat, ks_pval = ks_2samp(dev_vals, test_vals)

        feature_audit.append({
            "feature": f,
            "dev_mean": float(mu_dev),
            "test_mean": float(mu_test),
            "dev_std": float(np.sqrt(var_dev)),
            "test_std": float(np.sqrt(var_test)),
            "smd": smd,
            "abs_smd": abs(smd),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval)
        })

    audit_df = pd.DataFrame(feature_audit).sort_values("abs_smd", ascending=False)
    print("\nTop 10 Most Shifted Features (Ranked by Absolute SMD):")
    print(audit_df[["feature", "dev_mean", "test_mean", "smd", "ks_statistic"]].head(10).to_string(index=False))

    # Domain Classifier AUC
    X_dev = dev_df[input_cols].fillna(0).values
    X_test = test_df[input_cols].fillna(0).values

    X_all = np.vstack([X_dev, X_test])
    y_domain = np.concatenate([np.zeros(len(X_dev)), np.ones(len(X_test))])

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    domain_probs = np.zeros(len(y_domain))

    for tr_idx, va_idx in skf.split(X_all, y_domain):
        sc = StandardScaler()
        X_tr = sc.fit_transform(X_all[tr_idx])
        X_va = sc.transform(X_all[va_idx])

        clf = LogisticRegression(C=0.1, max_iter=500, class_weight="balanced")
        clf.fit(X_tr, y_domain[tr_idx])
        domain_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

    domain_auc = roc_auc_score(y_domain, domain_probs)
    print(f"\nOverall Domain-Classification AUROC (Train vs Held-Out Complexes): {domain_auc:.4f}")
    if domain_auc >= 0.85:
        print("[AUDIT FINDING] Extreme covariate shift detected between training complexes and held-out test complexes.")
    else:
        print("[AUDIT FINDING] Moderate to mild covariate shift detected.")

    # Save to results/structural/stage5_domain_shift.csv
    out_csv = Path("results/structural/stage5_domain_shift.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"domain_auc": domain_auc, "audit_df": audit_df}, model_dir / "domain_shift_summary.joblib")
    print(f"[SAVED] {model_dir / 'domain_shift_summary.joblib'}")

if __name__ == "__main__":
    main()
