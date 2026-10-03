#!/usr/bin/env python3
"""
STAGE 103 - SCRIPT 30: INTEGRATED MODEL EVALUATION
Author: Lead ML Engineer
Date: October 2026

Mission:
Execute Step 4 (Integration):
  - Predict with Stage 98 prediction as an input feature
  - New interface features penalized (unpenalized weight on Stage 98, ridge penalty alpha=100.0 on new features)
  - Exactly one configuration, chosen a priori:
      y = w_s98 * y_s98 + w_1 * rank_local_pmpnn_vanilla_llr_interface + w_2 * rank_local_pmpnn_soluble_llr_interface
  - Strict 5-fold GroupKFold by cluster_id (40% sequence homology) repeated across 3 seeds (42, 100, 2026)

Outputs:
  - artifacts/stage103/STAGE103_OOF_PREDICTIONS.csv
  - artifacts/stage103/STAGE103_MODEL_COMPARISON.csv
  - artifacts/stage103/STAGE103_MODEL_SELECTION.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def evaluate_metrics(y_true, y_pred, complexes, sst_ref, base_pred=None):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    r2 = float(1.0 - sse / sst_ref)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    
    wins, losses, ties = 0, 0, 0
    if base_pred is not None:
        for c in np.unique(complexes):
            m = (complexes == c)
            c_base = np.sum((y_true[m] - base_pred[m]) ** 2)
            c_curr = np.sum((y_true[m] - y_pred[m]) ** 2)
            if c_curr < c_base - 1e-5:
                wins += 1
            elif c_curr > c_base + 1e-5:
                losses += 1
            else:
                ties += 1
    return {
        "sse": sse, "r2": r2, "rmse": rmse, "mae": mae,
        "pearson_r": pr, "spearman_rho": sr,
        "wins": wins, "losses": losses, "ties": ties
    }

def fit_unpenalized_s98_ridge(X_all, y_true_fold, alpha=100.0):
    p = X_all.shape[1]
    P = np.zeros((p, p))
    P[1:, 1:] = alpha * np.eye(p - 1)
    XtX = X_all.T @ X_all
    Xty = X_all.T @ y_true_fold
    return np.linalg.solve(XtX + P, Xty)

def main():
    print("=" * 80)
    print("STAGE 103 - SCRIPT 30: INTEGRATED MODEL EVALUATION")
    print("=" * 80)
    
    feat_path = "artifacts/stage103/STAGE103_FEATURES.parquet"
    splits_path = "artifacts/stage102/STAGE102_CV_SPLITS.json"
    
    df = pd.read_parquet(feat_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        all_splits = json.load(f)
        
    dev_mask = df["cohort"] == "DEVELOPMENT"
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    N = len(df_dev)
    
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    complexes = df_dev["complex_id"].values
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    print(f"Development Cohort: N={N} mutations across {df_dev['complex_id'].nunique()} complexes.")
    print(f"Stage 98 Reference: Dev SSE = {sse_s98:.4f}, Dev R² = {r2_s98:.6f}")
    
    # Selected a priori:
    candidate_features = [
        "rank_local_pmpnn_vanilla_llr_interface",
        "rank_local_pmpnn_soluble_llr_interface"
    ]
    print(f"Integrating features: {candidate_features} (unpenalized Stage 98, alpha=100.0)")
    
    X_new = df_dev[candidate_features].values
    X_all = np.column_stack([y_s98, X_new])
    
    seeds = ["seed_42", "seed_100", "seed_2026"]
    seed_records = []
    seed_preds = []
    
    for sname in seeds:
        splits = all_splits[sname]
        p_oof = np.zeros(N)
        for split in splits:
            tr = split["train_indices"]
            va = split["val_indices"]
            w = fit_unpenalized_s98_ridge(X_all[tr], y_true[tr], alpha=100.0)
            p_oof[va] = X_all[va] @ w
        m = evaluate_metrics(y_true, p_oof, complexes, sst_dev, base_pred=y_s98)
        seed_records.append(m)
        seed_preds.append(p_oof)
        
    mean_sse = float(np.mean([m["sse"] for m in seed_records]))
    mean_r2 = float(np.mean([m["r2"] for m in seed_records]))
    delta_sse = mean_sse - sse_s98
    delta_r2 = mean_r2 - r2_s98
    mean_wins = float(np.mean([m["wins"] for m in seed_records]))
    mean_losses = float(np.mean([m["losses"] for m in seed_records]))
    
    print(f"\nStage 103 Candidate Performance (3-seed mean):")
    print(f"  Dev SSE:  {mean_sse:.4f} (ΔSSE = {delta_sse:+.4f})")
    print(f"  Dev R²:   {mean_r2:.6f} (ΔR² = {delta_r2:+.6f})")
    print(f"  Complex Wins / Losses vs Stage 98: {mean_wins:.1f} / {mean_losses:.1f}")
    
    avg_pred = np.mean(seed_preds, axis=0)
    
    # Store OOF predictions
    df_oof = pd.DataFrame({
        "mutation_identifier": df_dev["mutation_identifier"].values,
        "complex_id": complexes,
        "cluster_id": df_dev["cluster_id"].values,
        "mutation_type": df_dev["mutation_type"].values,
        "y_true": y_true,
        "y_stage98": y_s98,
        "pred_stage103_candidate": avg_pred
    })
    
    df_comp = pd.DataFrame([
        {
            "model_name": "Stage 98 Frozen Champion Reference",
            "mean_sse": sse_s98,
            "delta_sse": 0.0,
            "mean_r2": r2_s98,
            "delta_r2": 0.0,
            "wins_vs_s98": 0.0,
            "losses_vs_s98": 0.0
        },
        {
            "model_name": "Stage 103 Nucleic-Acid Inverse Folding Model",
            "mean_sse": mean_sse,
            "delta_sse": delta_sse,
            "mean_r2": mean_r2,
            "delta_r2": delta_r2,
            "wins_vs_s98": mean_wins,
            "losses_vs_s98": mean_losses
        }
    ])
    
    out_oof = "artifacts/stage103/STAGE103_OOF_PREDICTIONS.csv"
    out_comp = "artifacts/stage103/STAGE103_MODEL_COMPARISON.csv"
    out_sel = "artifacts/stage103/STAGE103_MODEL_SELECTION.json"
    
    df_oof.to_csv(out_oof, index=False)
    df_oof.to_csv("results/stage103/STAGE103_OOF_PREDICTIONS.csv", index=False)
    
    df_comp.to_csv(out_comp, index=False)
    df_comp.to_csv("results/stage103/STAGE103_MODEL_COMPARISON.csv", index=False)
    
    selection = {
        "champion": "Stage 98",
        "stage98_dev_sse": sse_s98,
        "stage98_dev_r2": r2_s98,
        "stage103_dev_sse": mean_sse,
        "stage103_delta_sse": delta_sse,
        "stage103_dev_r2": mean_r2,
        "candidate_features": candidate_features,
        "dev_gate_criteria_delta_sse_le_neg15": bool(delta_sse <= -15.0)
    }
    with open(out_sel, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
    with open("results/stage103/STAGE103_MODEL_SELECTION.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
        
    print(f"\nSaved OOF predictions -> {out_oof}")
    print(f"Saved model comparison -> {out_comp}")
    print("=" * 80)

if __name__ == "__main__":
    main()
