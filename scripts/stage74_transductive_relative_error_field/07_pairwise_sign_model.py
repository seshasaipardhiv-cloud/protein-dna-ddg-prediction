"""
Stage 74 - Script 07: Pairwise Directional Sign Model
Trains a calibrated classifier to predict the sign of the pairwise residual:
  sign(r_ij) in {-1, +1}
Computes calibrated sign confidence P(sign correct):
  confidence_ij = |2 * P(r_ij > 0) - 1| in [0, 1]
Outputs:
  results/stage74/stage74_pairwise_sign_metrics.json
  results/stage74/stage74_pairwise_sign_dev.npy
  results/stage74/stage74_pairwise_sign_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss

PAIR_FEAT_COLS = [
    "diff_s66", "diff_charge", "diff_volume", "diff_hydropathy",
    "diff_contact_density", "diff_total_contacts", "diff_hb_total",
    "diff_delta_elec", "diff_delta_vdw", "diff_mut_sasa",
    "diff_exp_mean", "diff_exp_std", "feat_dist",
    "same_charge_sign", "same_volume_sign"
]

def main():
    print("=== Stage 74 - Step 07: Pairwise Directional Sign Model ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_pairs_dev = pd.read_parquet("results/stage74/stage74_pairs_dev.parquet")
    df_pairs_bench = pd.read_parquet("results/stage74/stage74_pairs_bench.parquet")
    
    X_dev = df_pairs_dev[PAIR_FEAT_COLS].values
    r_dev = df_pairs_dev['r_ij'].values
    y_sign_dev = (r_dev > 0).astype(int)
    groups_dev = df_pairs_dev['complex_id'].values
    
    X_bench = df_pairs_bench[PAIR_FEAT_COLS].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    # 1. Complete-Complex GroupKFold Evaluation
    gkf = GroupKFold(n_splits=5)
    prob_oof = np.zeros(len(y_sign_dev))
    
    print(f"  Training Pairwise Sign Classifier under 5-Fold Complete-Complex GroupKFold...")
    for tr_idx, va_idx in gkf.split(Z_dev, y_sign_dev, groups=groups_dev):
        clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev[tr_idx], y_sign_dev[tr_idx])
        prob_oof[va_idx] = clf.predict_proba(Z_dev[va_idx])[:, 1]
        
    pred_sign_oof = (prob_oof >= 0.5).astype(int)
    acc = float(accuracy_score(y_sign_dev, pred_sign_oof))
    auc = float(roc_auc_score(y_sign_dev, prob_oof))
    brier = float(brier_score_loss(y_sign_dev, prob_oof))
    
    # High confidence subset
    confidence_oof = np.abs(2.0 * prob_oof - 1.0)
    high_conf_mask = confidence_oof >= 0.30
    acc_high = float(accuracy_score(y_sign_dev[high_conf_mask], pred_sign_oof[high_conf_mask]))
    
    print(f"    Sign Overall Accuracy:      {acc*100:.2f}%")
    print(f"    Sign ROC AUC:               {auc:.4f}")
    print(f"    Sign Brier Score:           {brier:.4f}")
    print(f"    High Confidence Accuracy:   {acc_high*100:.2f}% (covering {np.mean(high_conf_mask)*100:.1f}% of pairs)")
    
    # 2. Fit Final Model on Full Development Data
    final_clf = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(Z_dev, y_sign_dev)
    prob_bench = final_clf.predict_proba(Z_bench)[:, 1]
    confidence_bench = np.abs(2.0 * prob_bench - 1.0)
    
    np.save("results/stage74/stage74_pairwise_sign_dev.npy", prob_oof)
    np.save("results/stage74/stage74_pairwise_sign_bench.npy", prob_bench)
    
    # Update benchmark predictions with sign probability and confidence
    df_pair_preds = pd.read_csv("results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv")
    df_pair_preds["prob_sign_pos"] = prob_bench
    df_pair_preds["sign_confidence"] = confidence_bench
    df_pair_preds.to_csv("results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv", index=False)
    
    metrics = {
        "overall_accuracy": acc,
        "roc_auc": auc,
        "brier_score": brier,
        "high_confidence_accuracy": acc_high,
        "high_confidence_coverage": float(np.mean(high_conf_mask))
    }
    with open("results/stage74/stage74_pairwise_sign_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"  Saved stage74_pairwise_sign_metrics.json")

if __name__ == "__main__":
    main()
