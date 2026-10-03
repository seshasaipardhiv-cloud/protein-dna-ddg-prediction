#!/usr/bin/env python3
"""
STAGE 102 - SCRIPT 30: MODEL INTEGRATION (NEW FEATURES + STAGE 98 INPUT FEATURE)
Author: Lead ML Engineer
Date: October 2026

Mission:
Develop and evaluate candidate models combining new information sources with the Stage 98 prediction as an input feature:
  - Shared model schema across protein and DNA mutations with mutation_type indicator
  - Model 1: Regularized Ridge on rank-normalized new features + Stage 98 (alpha=100.0)
  - Model 2: Regularized LightGBM (min_child_samples=40, max_depth=3, learning_rate=0.03)
  - Model 3: Selective Regularized Ridge on top-performing orthogonal signals
  - Model 4: Stage 98 Champion Reference

Validation:
  Strict 5-fold GroupKFold by cluster_id (40% sequence homology) repeated across 3 seeds (42, 100, 2026).

Outputs:
  - artifacts/stage102/STAGE102_OOF_PREDICTIONS.csv
  - artifacts/stage102/STAGE102_MODEL_COMPARISON.csv
  - artifacts/stage102/STAGE102_MODEL_SELECTION.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
import lightgbm as lgb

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
            m = complexes == c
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

def fit_regularized_ridge_with_unpenalized_s98(X_new, y_s98, y_target, alpha=100.0):
    """
    Fits y = w_s98 * y_s98 + W_new * X_new
    where w_s98 is unpenalized and W_new is L2-penalized by alpha.
    """
    X_full = np.column_stack([y_s98, X_new])
    p = X_full.shape[1]
    P = np.zeros((p, p))
    P[1:, 1:] = alpha * np.eye(p - 1)
    
    # Normal equations: (X^T X + P) w = X^T y
    XtX = X_full.T @ X_full
    Xty = X_full.T @ y_target
    w = np.linalg.solve(XtX + P, Xty)
    return w

def main():
    print("=" * 80)
    print("STAGE 102 - SCRIPT 30: MODEL INTEGRATION & REPEATED-SEED EVALUATION")
    print("=" * 80)
    
    feat_path = "artifacts/stage102/STAGE102_FEATURES.parquet"
    splits_path = "artifacts/stage102/STAGE102_CV_SPLITS.json"
    meta_path = "artifacts/stage102/STAGE102_FEATURE_METADATA.json"
    
    df = pd.read_parquet(feat_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        all_splits = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    dev_mask = df["cohort"] == "DEVELOPMENT"
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    N = len(df_dev)
    
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    complexes = df_dev["complex_id"].values
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    
    print(f"Loaded Development Cohort: N={N} mutations across {df_dev['complex_id'].nunique()} complexes.")
    print(f"Dev SST: {sst_dev:.4f}, Stage 98 Champion Dev SSE: {sse_s98:.4f}")
    
    clean_cols = meta["clean_rank_cols"]
    top_cols = [
        "rank_local_pmpnn_soluble_010",
        "rank_local_dE_hbond",
        "rank_local_dna_direct_hbonds",
        "rank_local_dna_water_mediated"
    ]
    # Filter to existing clean cols
    top_cols = [c for c in top_cols if c in clean_cols]
    
    # Shared model features: add mutation_type indicator (0 for protein, 1 for DNA)
    df_dev["is_dna_mutation"] = (df_dev["mutation_type"] == "dna").astype(float)
    
    seeds = ["seed_42", "seed_100", "seed_2026"]
    
    # Store predictions for all models
    oof_predictions = {
        "mutation_identifier": df_dev["mutation_identifier"].values,
        "complex_id": complexes,
        "cluster_id": df_dev["cluster_id"].values,
        "mutation_type": df_dev["mutation_type"].values,
        "y_true": y_true,
        "y_stage98": y_s98,
        "pred_stage102_ridge_all": np.zeros(N),
        "pred_stage102_lgb": np.zeros(N),
        "pred_stage102_ridge_top": np.zeros(N),
    }
    
    model_records = []
    
    for model_name, feat_set, model_type in [
        ("Model 1: Ridge (All Clean Rank Features)", clean_cols, "ridge"),
        ("Model 2: LightGBM (All Clean Rank Features)", clean_cols, "lgb"),
        ("Model 3: Selective Ridge (Top Orthogonal Signals)", top_cols, "ridge_top")
    ]:
        print(f"\nEvaluating {model_name}...")
        seed_metrics = []
        seed_preds = []
        
        for sname in seeds:
            splits = all_splits[sname]
            p_s = np.zeros(N)
            
            X_feats = df_dev[feat_set].values
            # Append mutation_type indicator
            X_all = np.column_stack([X_feats, df_dev["is_dna_mutation"].values])
            
            for split in splits:
                tr = split["train_indices"]
                va = split["val_indices"]
                
                if model_type.startswith("ridge"):
                    alpha_val = 100.0 if model_type == "ridge" else 50.0
                    w = fit_regularized_ridge_with_unpenalized_s98(X_all[tr], y_s98[tr], y_true[tr], alpha=alpha_val)
                    X_va_full = np.column_stack([y_s98[va], X_all[va]])
                    p_s[va] = X_va_full @ w
                elif model_type == "lgb":
                    # Input features: [y_stage98, X_all]
                    X_lgb = np.column_stack([y_s98, X_all])
                    m_lgb = lgb.LGBMRegressor(
                        n_estimators=25, max_depth=2, num_leaves=4,
                        min_child_samples=40, learning_rate=0.03,
                        random_state=42, verbose=-1
                    )
                    m_lgb.fit(X_lgb[tr], y_true[tr])
                    p_s[va] = m_lgb.predict(X_lgb[va])
                    
            m_eval = evaluate_metrics(y_true, p_s, complexes, sst_dev, base_pred=y_s98)
            seed_metrics.append(m_eval)
            seed_preds.append(p_s)
            
        mean_sse = float(np.mean([m["sse"] for m in seed_metrics]))
        mean_r2 = float(np.mean([m["r2"] for m in seed_metrics]))
        delta_sse = mean_sse - sse_s98
        mean_wins = float(np.mean([m["wins"] for m in seed_metrics]))
        mean_losses = float(np.mean([m["losses"] for m in seed_metrics]))
        
        print(f"  3-Seed Mean Dev SSE: {mean_sse:.4f} (ΔSSE = {delta_sse:+.4f})")
        print(f"  3-Seed Mean Dev R²:  {mean_r2:.6f}")
        print(f"  Complex Wins / Losses vs Stage 98: {mean_wins:.1f} / {mean_losses:.1f}")
        
        # Save average prediction across seeds
        avg_pred = np.mean(seed_preds, axis=0)
        if model_type == "ridge":
            oof_predictions["pred_stage102_ridge_all"] = avg_pred
        elif model_type == "lgb":
            oof_predictions["pred_stage102_lgb"] = avg_pred
        elif model_type == "ridge_top":
            oof_predictions["pred_stage102_ridge_top"] = avg_pred
            
        model_records.append({
            "model_name": model_name,
            "mean_sse": mean_sse,
            "delta_sse": delta_sse,
            "mean_r2": mean_r2,
            "delta_r2": mean_r2 - (1.0 - sse_s98 / sst_dev),
            "wins_vs_s98": mean_wins,
            "losses_vs_s98": mean_losses
        })
        
    # Baseline record for Stage 98
    base_m = evaluate_metrics(y_true, y_s98, complexes, sst_dev)
    model_records.append({
        "model_name": "Stage 98 Frozen Champion Reference",
        "mean_sse": sse_s98,
        "delta_sse": 0.0,
        "mean_r2": 1.0 - sse_s98 / sst_dev,
        "delta_r2": 0.0,
        "wins_vs_s98": 0.0,
        "losses_vs_s98": 0.0
    })
    
    # Save artifacts
    df_oof = pd.DataFrame(oof_predictions)
    df_comp = pd.DataFrame(model_records)
    
    out_oof = "artifacts/stage102/STAGE102_OOF_PREDICTIONS.csv"
    out_comp = "artifacts/stage102/STAGE102_MODEL_COMPARISON.csv"
    out_sel = "artifacts/stage102/STAGE102_MODEL_SELECTION.json"
    
    df_oof.to_csv(out_oof, index=False)
    df_oof.to_csv("results/stage102/STAGE102_OOF_PREDICTIONS.csv", index=False)
    
    df_comp.to_csv(out_comp, index=False)
    df_comp.to_csv("results/stage102/STAGE102_MODEL_COMPARISON.csv", index=False)
    
    # Find best model
    df_cands = df_comp[df_comp["model_name"] != "Stage 98 Frozen Champion Reference"]
    best_cand = df_cands.sort_values("mean_sse").iloc[0]
    
    selection = {
        "champion": "Stage 98",
        "stage98_dev_sse": sse_s98,
        "stage98_dev_r2": 1.0 - sse_s98 / sst_dev,
        "best_candidate_name": best_cand["model_name"],
        "best_candidate_sse": float(best_cand["mean_sse"]),
        "best_candidate_delta_sse": float(best_cand["delta_sse"]),
        "best_candidate_r2": float(best_cand["mean_r2"]),
        "dev_gate_passed": bool(best_cand["delta_sse"] <= -15.0)
    }
    
    with open(out_sel, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
    with open("results/stage102/STAGE102_MODEL_SELECTION.json", "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=2)
        
    print(f"\nModel Selection Summary:")
    print(f"  Stage 98 Dev SSE: {sse_s98:.4f}")
    print(f"  Best Candidate:   {best_cand['model_name']}")
    print(f"  Candidate Dev SSE: {best_cand['mean_sse']:.4f} (ΔSSE = {best_cand['delta_sse']:+.4f})")
    print(f"  Dev Gate Pass (ΔSSE <= -15.0): {selection['dev_gate_passed']}")
    print(f"\nSaved OOF predictions -> {out_oof}")
    print(f"Saved model comparison -> {out_comp}")
    print("=" * 80)

if __name__ == "__main__":
    main()
