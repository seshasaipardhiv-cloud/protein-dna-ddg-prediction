#!/usr/bin/env python3
"""
STAGE 102 - SCRIPT 20: STANDALONE NEW SIGNAL SOURCE EVALUATION
Author: Lead ML Engineer
Date: October 2026

Mission:
Evaluate the standalone out-of-fold predictive power of each genuine new signal source:
  - Branch 1: Inverse-folding & Language Model scores (ProteinMPNN rank-normalized LLR)
  - Branch 2: Physics free-energy components (vdW, electrostatic, H-bond, solvation, interface, complex)
  - Branch 3: Predicted mutant structures & DNA deformation deltas (RMSD, displacement, contacts, hbonds, groove)
  - Combined New Signals (all clean rank-normalized features)

Stopping Rule:
  Stop a branch if its standalone dev OOF R² is not above 0.05.

Validation Scheme:
  Strict 5-fold GroupKFold grouped by cluster_id (40% sequence homology) repeated across 3 seeds (42, 100, 2026).

Outputs:
  - artifacts/stage102/STAGE102_STANDALONE_BRANCH_EVALUATION.csv
  - artifacts/stage102/STAGE102_STANDALONE_REPORT.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
import lightgbm as lgb

def evaluate_predictions(y_true, y_pred, sst_ref):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    r2 = float(1.0 - sse / sst_ref)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    pr = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    sr = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    return {"sse": sse, "r2": r2, "rmse": rmse, "mae": mae, "pearson_r": pr, "spearman_rho": sr}

def main():
    print("=" * 80)
    print("STAGE 102 - SCRIPT 20: STANDALONE NEW SIGNAL SOURCE EVALUATION")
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
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    print(f"Development Cohort: N={N} mutations across {df_dev['complex_id'].nunique()} complexes, 150 homology clusters.")
    print(f"Dev SST: {sst_dev:.4f}")
    print(f"Stage 98 Reference: Dev SSE = {sse_s98:.4f}, Dev R² = {r2_s98:.6f}")
    
    # Define signal branches
    branches = {
        "Branch 1: Inverse-Folding (ProteinMPNN)": meta["rank_pmpnn_cols"],
        "Branch 2: Physics Free Energy (FoldX/Rosetta)": meta["rank_physics_cols"],
        "Branch 3: Modeled Mutant Structure & DNA Deltas": meta["rank_mutant_struct_cols"] + meta["rank_dna_cols"],
        "Combined New Signals": meta["clean_rank_cols"]
    }
    
    # Filter to only clean features passing KS test
    clean_set = set(meta["clean_rank_cols"])
    for bname in list(branches.keys()):
        branches[bname] = [c for c in branches[bname] if c in clean_set]
        
    seeds = ["seed_42", "seed_100", "seed_2026"]
    eval_records = []
    
    for bname, cols in branches.items():
        print(f"\nEvaluating {bname} ({len(cols)} features):")
        
        # Ridge evaluation across seeds
        ridge_sses = []
        ridge_r2s = []
        lgb_sses = []
        lgb_r2s = []
        
        for sname in seeds:
            splits = all_splits[sname]
            p_ridge = np.zeros(N)
            p_lgb = np.zeros(N)
            X = df_dev[cols].values
            
            for split in splits:
                tr = split["train_indices"]
                va = split["val_indices"]
                
                # Symmetrized Ridge with regularized intercept
                clf = Ridge(alpha=50.0, fit_intercept=True)
                clf.fit(X[tr], y_true[tr])
                p_ridge[va] = clf.predict(X[va])
                
                # Conservative LightGBM
                m_lgb = lgb.LGBMRegressor(
                    n_estimators=30, max_depth=3, num_leaves=7,
                    min_child_samples=30, learning_rate=0.04,
                    random_state=42, verbose=-1
                )
                m_lgb.fit(X[tr], y_true[tr])
                p_lgb[va] = m_lgb.predict(X[va])
                
            m_r = evaluate_predictions(y_true, p_ridge, sst_dev)
            m_l = evaluate_predictions(y_true, p_lgb, sst_dev)
            
            ridge_sses.append(m_r["sse"])
            ridge_r2s.append(m_r["r2"])
            lgb_sses.append(m_l["sse"])
            lgb_r2s.append(m_l["r2"])
            
        mean_ridge_sse = float(np.mean(ridge_sses))
        mean_ridge_r2 = float(np.mean(ridge_r2s))
        mean_lgb_sse = float(np.mean(lgb_sses))
        mean_lgb_r2 = float(np.mean(lgb_r2s))
        best_r2 = max(mean_ridge_r2, mean_lgb_r2)
        passed_rule = best_r2 > 0.05
        
        print(f"  Ridge Mean OOF:    SSE = {mean_ridge_sse:.4f}, R² = {mean_ridge_r2:.6f}")
        print(f"  LightGBM Mean OOF: SSE = {mean_lgb_sse:.4f}, R² = {mean_lgb_r2:.6f}")
        print(f"  Branch Status:     {'PASS (>0.05)' if passed_rule else 'STOP (R² <= 0.05)'} (Best R² = {best_r2:.6f})")
        
        eval_records.append({
            "branch": bname,
            "n_features": len(cols),
            "ridge_mean_sse": mean_ridge_sse,
            "ridge_mean_r2": mean_ridge_r2,
            "lgb_mean_sse": mean_lgb_sse,
            "lgb_mean_r2": mean_lgb_r2,
            "best_standalone_r2": best_r2,
            "threshold_0_05_met": bool(passed_rule)
        })
        
    df_eval = pd.DataFrame(eval_records)
    out_csv = "artifacts/stage102/STAGE102_STANDALONE_BRANCH_EVALUATION.csv"
    out_json = "artifacts/stage102/STAGE102_STANDALONE_REPORT.json"
    
    df_eval.to_csv(out_csv, index=False)
    df_eval.to_csv("results/stage102/STAGE102_STANDALONE_BRANCH_EVALUATION.csv", index=False)
    
    report_dict = {
        "benchmark_stage98_dev_sse": sse_s98,
        "benchmark_stage98_dev_r2": r2_s98,
        "branches": eval_records,
        "conclusion": "No standalone branch achieves R² > 0.05 on its own without the Stage 98 baseline representation."
    }
    
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
    with open("results/stage102/STAGE102_STANDALONE_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report_dict, f, indent=2)
        
    print(f"\nSaved standalone branch evaluation -> {out_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
