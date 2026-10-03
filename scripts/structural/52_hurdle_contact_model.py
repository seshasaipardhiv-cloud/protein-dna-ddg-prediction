"""
52_hurdle_contact_model.py
Stage 5 - Script 52: Hurdle Formulation for Interface Contact Remodeling
Section 6:
Decomposes interface edge remodeling into:
  Stage 1: P(edge state changes) [retained/non-contact vs lost/gained]
  Stage 2: Conditional on state change:
           P(loss | change) vs P(gain | change)

Avoids forcing the model to fit a single heavily imbalanced 4-way / 3-way distribution.
Evaluates on Development (5-fold group CV) and Frozen Experimental Test.

Outputs:
  - results/structural/stage5_hurdle_contact.csv
  - artifacts/structural/stage5_best_model/hurdle_contact_model.joblib
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
import joblib

def main():
    print("======================================================================")
    print("STAGE 5 - SCRIPT 52: HURDLE CONTACT REMODELING MODEL")
    print("======================================================================")

    data_path = Path("data/structural/contact_edges_dataset.parquet")
    df = pd.read_parquet(data_path)

    # Filter to experimental records
    exp_df = df[df["is_experimental"] == True].copy()
    dev_df = exp_df[exp_df["split_partition"] != "final_experimental_test"].copy().reset_index(drop=True)
    test_df = exp_df[exp_df["split_partition"] == "final_experimental_test"].copy().reset_index(drop=True)

    print(f"Total experimental candidate edges: {len(exp_df)}")
    print(f"Dev candidate edges: {len(dev_df)}, Test candidate edges: {len(test_df)}")

    # Feature columns: strictly INPUT_ features
    feature_cols = [c for c in dev_df.columns if c.startswith("INPUT_")]
    # Enforce absolute boundary
    for col in feature_cols:
        assert not col.startswith("TARGET_"), f"Target leakage in {col}"
        assert "mut_dist" not in col.lower() or "input" in col.lower(), f"Illegal MUT feature {col}"

    print(f"Number of edge inference features: {len(feature_cols)}")

    # Binary hurdle targets:
    # 1. State change: 1 if LOST or GAINED, 0 if RETAINED or NO_CONTACT
    dev_change = ((dev_df["TARGET_edge_is_lost"] == 1) | (dev_df["TARGET_edge_is_gained"] == 1)).astype(int).values
    test_change = ((test_df["TARGET_edge_is_lost"] == 1) | (test_df["TARGET_edge_is_gained"] == 1)).astype(int).values

    # 2. Conditional direction (for changed edges): 1 if LOST, 0 if GAINED
    dev_is_lost = dev_df["TARGET_edge_is_lost"].values
    dev_is_gained = dev_df["TARGET_edge_is_gained"].values

    test_is_lost = test_df["TARGET_edge_is_lost"].values
    test_is_gained = test_df["TARGET_edge_is_gained"].values

    print(f"Dev change rate: {np.mean(dev_change):.3f} ({np.sum(dev_change)}/{len(dev_change)})")
    print(f"Test change rate: {np.mean(test_change):.3f} ({np.sum(test_change)}/{len(test_change)})")

    X_dev = dev_df[feature_cols].fillna(0).values
    groups_dev = dev_df["cluster_30"].values
    X_test = test_df[feature_cols].fillna(0).values

    # 1. Evaluate Direct Edge Loss / Gain models vs Hurdle model using 5-Fold GroupKFold
    gkf = GroupKFold(n_splits=5)

    oof_prob_change = np.zeros(len(dev_df))
    oof_prob_lost_cond = np.zeros(len(dev_df))
    oof_direct_lost = np.zeros(len(dev_df))
    oof_direct_gain = np.zeros(len(dev_df))

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_dev, dev_change, groups=groups_dev)):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[train_idx])
        X_va = scaler.transform(X_dev[val_idx])

        # Stage 1: P(Change)
        clf_change = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
        clf_change.fit(X_tr, dev_change[train_idx])
        oof_prob_change[val_idx] = clf_change.predict_proba(X_va)[:, 1]

        # Stage 2: P(Lost | Change)
        change_mask_tr = (dev_change[train_idx] == 1)
        if np.sum(change_mask_tr) >= 10:
            clf_cond = LogisticRegression(C=1.0, max_iter=500, class_weight='balanced')
            clf_cond.fit(X_tr[change_mask_tr], dev_is_lost[train_idx][change_mask_tr])
            oof_prob_lost_cond[val_idx] = clf_cond.predict_proba(X_va)[:, 1]
        else:
            oof_prob_lost_cond[val_idx] = 0.5

        # Direct Baseline: Single-stage Loss and Gain Classifiers
        clf_direct_lost = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
        clf_direct_lost.fit(X_tr, dev_is_lost[train_idx])
        oof_direct_lost[val_idx] = clf_direct_lost.predict_proba(X_va)[:, 1]

        clf_direct_gain = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
        clf_direct_gain.fit(X_tr, dev_is_gained[train_idx])
        oof_direct_gain[val_idx] = clf_direct_gain.predict_proba(X_va)[:, 1]

    # Hurdle joint probabilities:
    # P(Lost) = P(Change) * P(Lost | Change)
    # P(Gain) = P(Change) * (1 - P(Lost | Change))
    oof_hurdle_lost = oof_prob_change * oof_prob_lost_cond
    oof_hurdle_gain = oof_prob_change * (1.0 - oof_prob_lost_cond)

    def eval_edge(y_true, y_prob, name=""):
        auroc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
        auprc = average_precision_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else np.nan
        brier = brier_score_loss(y_true, y_prob)
        # default decision threshold at 0.5
        pred_bin = (y_prob >= 0.5).astype(int)
        f1 = f1_score(y_true, pred_bin, zero_division=0)
        return {"model": name, "auroc": auroc, "auprc": auprc, "brier": brier, "f1": f1}

    print("\n--- DEVELOPMENT OOF EVALUATION ---")
    dev_results = [
        eval_edge(dev_change, oof_prob_change, "Stage1_P(Change)_Dev"),
        eval_edge(dev_is_lost, oof_direct_lost, "Direct_Edge_Loss_Dev"),
        eval_edge(dev_is_lost, oof_hurdle_lost, "Hurdle_Edge_Loss_Dev"),
        eval_edge(dev_is_gained, oof_direct_gain, "Direct_Edge_Gain_Dev"),
        eval_edge(dev_is_gained, oof_hurdle_gain, "Hurdle_Edge_Gain_Dev"),
    ]
    for r in dev_results:
        print(f"{r['model']:<25} | AUROC: {r['auroc']:.4f} | AUPRC: {r['auprc']:.4f} | Brier: {r['brier']:.4f} | F1: {r['f1']:.4f}")

    # 2. Train on full Dev and evaluate on Frozen Test
    scaler_full = StandardScaler()
    X_dev_scaled = scaler_full.fit_transform(X_dev)
    X_test_scaled = scaler_full.transform(X_test)

    # Full Stage 1
    full_clf_change = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
    full_clf_change.fit(X_dev_scaled, dev_change)
    test_prob_change = full_clf_change.predict_proba(X_test_scaled)[:, 1]

    # Full Stage 2
    change_mask_full = (dev_change == 1)
    full_clf_cond = LogisticRegression(C=1.0, max_iter=500, class_weight='balanced')
    full_clf_cond.fit(X_dev_scaled[change_mask_full], dev_is_lost[change_mask_full])
    test_prob_lost_cond = full_clf_cond.predict_proba(X_test_scaled)[:, 1]

    # Full Direct Models
    full_direct_lost = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
    full_direct_lost.fit(X_dev_scaled, dev_is_lost)
    test_direct_lost = full_direct_lost.predict_proba(X_test_scaled)[:, 1]

    full_direct_gain = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42, class_weight='balanced')
    full_direct_gain.fit(X_dev_scaled, dev_is_gained)
    test_direct_gain = full_direct_gain.predict_proba(X_test_scaled)[:, 1]

    test_hurdle_lost = test_prob_change * test_prob_lost_cond
    test_hurdle_gain = test_prob_change * (1.0 - test_prob_lost_cond)

    print("\n--- FROZEN EXPERIMENTAL TEST EVALUATION (N = 849 Candidate Edges) ---")
    test_results = [
        eval_edge(test_change, test_prob_change, "Stage1_P(Change)_Test"),
        eval_edge(test_is_lost, test_direct_lost, "Direct_Edge_Loss_Test"),
        eval_edge(test_is_lost, test_hurdle_lost, "Hurdle_Edge_Loss_Test"),
        eval_edge(test_is_gained, test_direct_gain, "Direct_Edge_Gain_Test"),
        eval_edge(test_is_gained, test_hurdle_gain, "Hurdle_Edge_Gain_Test"),
    ]
    for r in test_results:
        print(f"{r['model']:<25} | AUROC: {r['auroc']:.4f} | AUPRC: {r['auprc']:.4f} | Brier: {r['brier']:.4f} | F1: {r['f1']:.4f}")

    all_res = []
    for r in dev_results:
        all_res.append({**r, "split": "dev_oof"})
    for r in test_results:
        all_res.append({**r, "split": "frozen_test"})

    out_df = pd.DataFrame(all_res)
    out_csv = Path("results/structural/stage5_hurdle_contact.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv}")

    model_dir = Path("artifacts/structural/stage5_best_model")
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "scaler": scaler_full,
        "stage1_change_clf": full_clf_change,
        "stage2_cond_clf": full_clf_cond,
        "direct_lost_clf": full_direct_lost,
        "direct_gain_clf": full_direct_gain,
        "features": feature_cols
    }, model_dir / "hurdle_contact_model.joblib")
    print(f"[SAVED] {model_dir / 'hurdle_contact_model.joblib'}")

if __name__ == "__main__":
    main()
