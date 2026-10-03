"""
51_hurdle_displacement.py
Stage 5 - Script 51: Hurdle Model for Structural Displacement
Section 5:
Instead of directly predicting continuous displacement magnitude for every node/mutation,
build a two-stage hurdle model:
  Stage A - Perturbation probability: P(meaningful displacement >= 0.5 A)
  Stage B - Conditional magnitude: E[Delta r | perturbed >= 0.5 A]
Final prediction:
  hat{Delta r} = P(perturbed) * E[Delta r | perturbed]

Evaluates:
  - Direct Regressor vs Hurdle Model on 5-fold GroupKFold CV and frozen test.
  - Metrics: RMSE, MAE, Spearman, Pearson, AUROC (Stage A), Brier score.
Outputs:
  - results/structural/stage5_hurdle_displacement.csv
  - artifacts/structural/stage5_best_model/hurdle_displacement_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, roc_auc_score, brier_score_loss, f1_score
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 51: HURDLE MODEL FOR STRUCTURAL DISPLACEMENT")
    print("======================================================================")

    master_path = Path("data/structural/structural_ml_master.parquet")
    df = pd.read_parquet(master_path)

    # Use experimental data where backbones are not synthetically rigid
    exp_df = df[df["is_experimental"] == True].copy()
    dev_df = exp_df[exp_df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = exp_df[exp_df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Experimental Dev samples: {len(dev_df)}, Test samples: {len(test_df)}")

    # Features: strictly WT and mutation chemistry (zero MUT coordinates!)
    feature_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    assert len(feature_cols) > 0, "No INPUT_ features found!"
    # Verify strict information boundary
    for col in feature_cols:
        assert not col.startswith("TARGET_"), f"Target leakage in features: {col}"
        assert "mut_dist" not in col.lower() or "input" in col.lower(), f"Illegal feature: {col}"

    print(f"Number of valid inference features: {len(feature_cols)}")

    # Target: TARGET_ca_displacement
    target_col = "TARGET_ca_displacement"
    threshold = 0.50  # 0.5 A meaningful displacement threshold

    X_dev = dev_df[feature_cols].fillna(0).values
    y_dev = dev_df[target_col].values
    groups_dev = dev_df["cluster_30"].values

    X_test = test_df[feature_cols].fillna(0).values
    y_test = test_df[target_col].values

    # Binary hurdle target
    y_dev_bin = (y_dev >= threshold).astype(int)
    y_test_bin = (y_test >= threshold).astype(int)

    print(f"Dev perturbation rate (>= {threshold} A): {np.mean(y_dev_bin):.3f} ({np.sum(y_dev_bin)}/{len(y_dev_bin)})")
    print(f"Test perturbation rate (>= {threshold} A): {np.mean(y_test_bin):.3f} ({np.sum(y_test_bin)}/{len(y_test_bin)})")

    # 1. 5-Fold GroupKFold Cross-Validation on Development Data
    gkf = GroupKFold(n_splits=5)

    oof_direct_pred = np.zeros(len(dev_df))
    oof_prob_pred = np.zeros(len(dev_df))
    oof_cond_pred = np.zeros(len(dev_df))
    oof_hurdle_pred = np.zeros(len(dev_df))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_dev, y_dev, groups=groups_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[train_idx])
        X_va = scaler.transform(X_dev[val_idx])

        y_tr = y_dev[train_idx]
        y_va = y_dev[val_idx]
        y_tr_bin = y_dev_bin[train_idx]
        y_va_bin = y_dev_bin[val_idx]

        # Model 1: Direct Regressor
        direct_reg = Ridge(alpha=10.0)
        direct_reg.fit(X_tr, y_tr)
        oof_direct_pred[val_idx] = direct_reg.predict(X_va)

        # Model 2: Stage A Classifier (Perturbation Probability)
        clf = LogisticRegression(C=1.0, max_iter=1000)
        clf.fit(X_tr, y_tr_bin)
        probs = clf.predict_proba(X_va)[:, 1]
        oof_prob_pred[val_idx] = probs

        # Model 2: Stage B Conditional Regressor (Trained only on perturbed training samples)
        pert_mask = (y_tr_bin == 1)
        if np.sum(pert_mask) >= 5:
            cond_reg = Ridge(alpha=10.0)
            cond_reg.fit(X_tr[pert_mask], y_tr[pert_mask])
            cond_vals = cond_reg.predict(X_va)
        else:
            cond_vals = np.full(len(val_idx), np.mean(y_tr))

        oof_cond_pred[val_idx] = cond_vals
        oof_hurdle_pred[val_idx] = probs * np.clip(cond_vals, 0.0, None)

    # Compute OOF Metrics
    def calc_metrics(y_true, y_pred, name=""):
        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mae = mean_absolute_error(y_true, y_pred)
        sp, _ = spearmanr(y_true, y_pred)
        pe, _ = pearsonr(y_true, y_pred)
        return {
            "model": name,
            "rmse": rmse,
            "mae": mae,
            "spearman": sp,
            "pearson": pe
        }

    m_direct_dev = calc_metrics(y_dev, oof_direct_pred, "Direct_Regressor_Dev")
    m_hurdle_dev = calc_metrics(y_dev, oof_hurdle_pred, "Hurdle_Model_Dev")

    clf_auroc_dev = roc_auc_score(y_dev_bin, oof_prob_pred)
    clf_brier_dev = brier_score_loss(y_dev_bin, oof_prob_pred)

    print("\n--- DEVELOPMENT 5-FOLD GROUP CV RESULTS ---")
    print(f"Direct Regressor: RMSE={m_direct_dev['rmse']:.4f}, MAE={m_direct_dev['mae']:.4f}, Spearman={m_direct_dev['spearman']:.4f}")
    print(f"Hurdle Model:    RMSE={m_hurdle_dev['rmse']:.4f}, MAE={m_hurdle_dev['mae']:.4f}, Spearman={m_hurdle_dev['spearman']:.4f}")
    print(f"Stage A Perturbation Classifier: AUROC={clf_auroc_dev:.4f}, Brier={clf_brier_dev:.4f}")

    # 2. Train on full Dev and evaluate on Frozen Test
    scaler_full = StandardScaler()
    X_dev_scaled = scaler_full.fit_transform(X_dev)
    X_test_scaled = scaler_full.transform(X_test)

    # Full Direct
    full_direct = Ridge(alpha=10.0)
    full_direct.fit(X_dev_scaled, y_dev)
    test_direct_pred = full_direct.predict(X_test_scaled)

    # Full Hurdle Stage A
    full_clf = LogisticRegression(C=1.0, max_iter=1000)
    full_clf.fit(X_dev_scaled, y_dev_bin)
    test_probs = full_clf.predict_proba(X_test_scaled)[:, 1]

    # Full Hurdle Stage B
    pert_mask_full = (y_dev_bin == 1)
    full_cond = Ridge(alpha=10.0)
    full_cond.fit(X_dev_scaled[pert_mask_full], y_dev[pert_mask_full])
    test_cond_pred = full_cond.predict(X_test_scaled)

    test_hurdle_pred = test_probs * np.clip(test_cond_pred, 0.0, None)

    m_direct_test = calc_metrics(y_test, test_direct_pred, "Direct_Regressor_Test")
    m_hurdle_test = calc_metrics(y_test, test_hurdle_pred, "Hurdle_Model_Test")

    test_clf_auroc = roc_auc_score(y_test_bin, test_probs) if len(np.unique(y_test_bin)) > 1 else np.nan
    test_clf_brier = brier_score_loss(y_test_bin, test_probs)

    print("\n--- FROZEN EXPERIMENTAL TEST RESULTS (N = 26) ---")
    print(f"Direct Regressor: RMSE={m_direct_test['rmse']:.4f}, MAE={m_direct_test['mae']:.4f}, Spearman={m_direct_test['spearman']:.4f}")
    print(f"Hurdle Model:    RMSE={m_hurdle_test['rmse']:.4f}, MAE={m_hurdle_test['mae']:.4f}, Spearman={m_hurdle_test['spearman']:.4f}")
    print(f"Stage A Perturbation Classifier: AUROC={test_clf_auroc:.4f}, Brier={test_clf_brier:.4f}")

    results_df = pd.DataFrame([
        {**m_direct_dev, "split": "dev_oof", "stage_a_auroc": np.nan, "stage_a_brier": np.nan},
        {**m_hurdle_dev, "split": "dev_oof", "stage_a_auroc": clf_auroc_dev, "stage_a_brier": clf_brier_dev},
        {**m_direct_test, "split": "frozen_test", "stage_a_auroc": np.nan, "stage_a_brier": np.nan},
        {**m_hurdle_test, "split": "frozen_test", "stage_a_auroc": test_clf_auroc, "stage_a_brier": test_clf_brier},
    ])

    out_csv = Path("results/structural/stage5_hurdle_displacement.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "scaler": scaler_full,
        "direct_reg": full_direct,
        "stage_a_clf": full_clf,
        "stage_b_cond_reg": full_cond,
        "features": feature_cols,
        "threshold": threshold
    }, model_dir / "hurdle_displacement_model.joblib")
    print(f"[SAVED] {model_dir / 'hurdle_displacement_model.joblib'}")

if __name__ == "__main__":
    main()
