"""
Stage 94 - Script 04: Head 1 — Mechanism Direction / Sign Model
Author: Antigravity AI
Date: October 2026

Mission:
Learn P(residual > 0 | X) under strict 5-Fold GroupKFold.
Evaluates:
- Sign accuracy
- Balanced sign accuracy
- ROC-AUC
- Brier score
Outputs:
results/stage94/stage94_sign_oof.parquet
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, brier_score_loss
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def main():
    print("=" * 80)
    print("STAGE 94 - STEP 04: HEAD 1 — MECHANISM DIRECTION / SIGN MODEL")
    print("=" * 80)
    
    feat_path = "results/stage94/STAGE94_AMPLITUDE_FEATURES.parquet"
    fold_path = "results/stage94/stage94_cv_folds.csv"
    assert os.path.exists(feat_path) and os.path.exists(fold_path)
    
    df = pd.read_parquet(feat_path)
    df_folds = pd.read_csv(fold_path)
    df["cv_fold"] = df_folds["cv_fold"].values
    
    res = df["residual_s76"].values
    y_sign = (res > 0).astype(int)
    
    feature_cols = [
        "delta_charge", "delta_volume", "abs_delta_volume", "burial_frac", "wt_sasa", "mut_sasa", "delta_sasa",
        "min_base_dist", "min_phosphate_dist", "base_proximity_score", "phosphate_proximity_score", "dna_proximity_score",
        "total_base_contacts", "base_contact_density", "base_contact_loss_proxy",
        "debye_huckel_dna_field", "delta_elec_dna_field", "n_phosphates_within_6A", "elec_phosphate_interaction", "charge_x_dna_proximity",
        "buried_volume_loss", "cavity_destabilization_proxy", "packing_deficit_ratio", "volume_loss_x_burial_sq", "volume_loss_x_packing",
        "total_hbond_loss", "hbond_loss_x_dna_prox", "structural_coupling_score", "struct_coupling_x_packing", "close_contact_crowding",
        "strength_cavity", "strength_base_readout", "strength_electrostatic", "strength_structural_coupling", "strength_steric", "composite_mechanism_strength",
        "z_buried_volume_loss", "z_delta_elec_dna_field", "z_total_hbond_loss", "pct_cavity_destabilization_proxy", "pct_base_contact_density"
    ]
    
    oof_prob_hgb = np.zeros(len(df))
    oof_prob_log = np.zeros(len(df))
    
    for f in range(5):
        train_idx = np.where(df["cv_fold"] != f)[0]
        val_idx = np.where(df["cv_fold"] == f)[0]
        
        X_train = df.iloc[train_idx][feature_cols].values
        y_train = y_sign[train_idx]
        X_val = df.iloc[val_idx][feature_cols].values
        
        # 1. Conservative HGB Classifier
        hgb = HistGradientBoostingClassifier(
            max_depth=3,
            min_samples_leaf=35,
            l2_regularization=15.0,
            learning_rate=0.03,
            max_iter=60,
            random_state=42 + f
        )
        hgb.fit(X_train, y_train)
        oof_prob_hgb[val_idx] = hgb.predict_proba(X_val)[:, 1]
        
        # 2. Regularized Logistic Regression
        pipe_log = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.05, penalty="l2", random_state=42 + f))
        ])
        pipe_log.fit(X_train, y_train)
        oof_prob_log[val_idx] = pipe_log.predict_proba(X_val)[:, 1]
        
    # Evaluate HGB Sign Model
    acc_hgb = accuracy_score(y_sign, oof_prob_hgb > 0.5)
    bacc_hgb = balanced_accuracy_score(y_sign, oof_prob_hgb > 0.5)
    auc_hgb = roc_auc_score(y_sign, oof_prob_hgb)
    brier_hgb = brier_score_loss(y_sign, oof_prob_hgb)
    
    # Evaluate Log Sign Model
    acc_log = accuracy_score(y_sign, oof_prob_log > 0.5)
    bacc_log = balanced_accuracy_score(y_sign, oof_prob_log > 0.5)
    auc_log = roc_auc_score(y_sign, oof_prob_log)
    brier_log = brier_score_loss(y_sign, oof_prob_log)
    
    print("Sign Model OOF Results (5-Fold GroupKFold):")
    print(f"  HGB Classifier: Accuracy={acc_hgb:.4f}, BalancedAcc={bacc_hgb:.4f}, ROC-AUC={auc_hgb:.4f}, Brier={brier_hgb:.4f}")
    print(f"  Logistic Reg:   Accuracy={acc_log:.4f}, BalancedAcc={bacc_log:.4f}, ROC-AUC={auc_log:.4f}, Brier={brier_log:.4f}")
    
    # Select best sign model (HGB)
    df_sign_out = pd.DataFrame({
        "mutation_identifier": df["mutation_identifier"],
        "complex_id": df["complex_id"],
        "cv_fold": df["cv_fold"],
        "y_sign_true": y_sign,
        "prob_pos_hgb": oof_prob_hgb,
        "prob_pos_log": oof_prob_log,
        "signed_direction_hgb": 2.0 * oof_prob_hgb - 1.0,
        "signed_direction_log": 2.0 * oof_prob_log - 1.0
    })
    
    out_path = "results/stage94/stage94_sign_oof.parquet"
    df_sign_out.to_parquet(out_path, index=False)
    
    metrics = {
        "hgb": {"accuracy": acc_hgb, "balanced_acc": bacc_hgb, "roc_auc": auc_hgb, "brier": brier_hgb},
        "logistic": {"accuracy": acc_log, "balanced_acc": bacc_log, "roc_auc": auc_log, "brier": brier_log}
    }
    with open("results/stage94/stage94_sign_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
        
    print(f"Saved sign OOF predictions: {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
