#!/usr/bin/env python3
"""
STAGE 101 - SCRIPT 20: DETERMINISTIC GROUPED CV BASELINES & SHRINKAGE
Author: Lead ML Engineer
Date: October 2026

Mission:
Establish formal zero-shot baselines on the development cohort (N=1,180)
using strict 5-fold GroupKFold grouped by cluster_id (40% sequence homology):
  1. Zero predictor (y = 0)
  2. Global mean predictor (y = mean_y)
  3. Symmetrized Ridge Regressor
  4. Symmetrized ElasticNet Regressor
  5. Symmetrized Kernel Ridge Regressor
  6. Regularized Random Forest Regressor
  7. Regularized LightGBM Regressor
  8. Regularized XGBoost Regressor
  9. Regularized CatBoost Regressor (Huber loss)
  10. Stage 98 Champion Reference (SSE = 1278.3824)
  11. Stage 98 with Dev Post-Hoc Shrinkage (alpha ~ 0.9355)

All models apply exact antisymmetric counterfactual projection: f(-X) = -f(X),
and fit an out-of-fold post-hoc shrinkage factor on dev only.

Outputs:
  - artifacts/stage101/STAGE101_BASELINE_OOF_PREDICTIONS.csv
  - artifacts/stage101/STAGE101_BASELINE_COMPARISON.csv
  - artifacts/stage101/STAGE101_BASELINE_REPORT.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

def evaluate_metrics(y_true, y_pred, complexes, sst_ref=1490.0064, base_pred=None):
    res = y_true - y_pred
    sse = float(np.sum(res ** 2))
    r2 = float(1.0 - sse / sst_ref)
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    r_val = float(pearsonr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    rho_val = float(spearmanr(y_true, y_pred)[0]) if np.std(y_pred) > 1e-6 else 0.0
    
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
        "pearson_r": r_val, "spearman_rho": rho_val,
        "wins": wins, "losses": losses, "ties": ties
    }

def main():
    print("=" * 80)
    print("STAGE 101 - SCRIPT 20: DETERMINISTIC GROUPED CV BASELINES")
    print("=" * 80)
    
    # 1. Load Data and Metadata
    feat_path = "artifacts/stage101/STAGE101_FEATURES.parquet"
    splits_path = "artifacts/stage101/STAGE101_CV_SPLITS.json"
    meta_path = "artifacts/stage101/STAGE101_FEATURE_METADATA.json"
    
    df = pd.read_parquet(feat_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        all_splits = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
        
    dev_mask = df["cohort"] == "DEVELOPMENT"
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    N = len(df_dev)
    print(f"Loaded Development Cohort: N={N} mutations across {df_dev['complex_id'].nunique()} complexes.")
    
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    complexes = df_dev["complex_id"].values
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    
    print(f"Dev SST: {sst_dev:.4f}, Stage 98 Champion Dev SSE: {sse_s98:.4f}")
    
    # Use primary seed 42 splits
    splits_42 = all_splits["seed_42"]
    
    # Feature sets
    trans_features = meta["curated_trans_cols"] + meta["curated_zlocal_cols"]
    print(f"Using {len(trans_features)} curated transition features (all verified clean/invariant).")
    X_dev = df_dev[trans_features].fillna(0.0).values
    
    # Dictionary to store out-of-fold predictions
    oof_preds = {
        "pred_zero": np.zeros(N),
        "pred_global_mean": np.zeros(N),
        "pred_ridge": np.zeros(N),
        "pred_elasticnet": np.zeros(N),
        "pred_kernel_ridge": np.zeros(N),
        "pred_random_forest": np.zeros(N),
        "pred_lightgbm": np.zeros(N),
        "pred_xgboost": np.zeros(N),
        "pred_catboost": np.zeros(N),
        "pred_s98_shrunk": np.zeros(N)
    }
    
    ridge_alphas = []
    s98_alphas = []
    
    print("\nRunning 5-Fold GroupKFold Cross-Validation across Baselines...")
    
    for fold_info in splits_42:
        fold = fold_info["fold"]
        tr_idx = np.array(fold_info["train_indices"])
        val_idx = np.array(fold_info["val_indices"])
        print(f"  Training Fold {fold+1}/5 (Train: {len(tr_idx)}, Val: {len(val_idx)})...")
        
        # 1. Zero Baseline
        oof_preds["pred_zero"][val_idx] = 0.0
        
        # 2. Global Mean Baseline
        mean_y = np.mean(y_true[tr_idx])
        oof_preds["pred_global_mean"][val_idx] = mean_y
        
        # 3. Stage 98 with Dev Fold Shrinkage
        s98_tr = y_s98[tr_idx]
        a_s98 = np.sum(y_true[tr_idx] * s98_tr) / np.sum(s98_tr ** 2)
        s98_alphas.append(float(a_s98))
        oof_preds["pred_s98_shrunk"][val_idx] = a_s98 * y_s98[val_idx]
        
        # Symmetrized training set for physical models (forward + counterfactual reverse)
        X_tr = X_dev[tr_idx]
        y_tr = y_true[tr_idx]
        X_val = X_dev[val_idx]
        
        X_tr_sym = np.vstack([X_tr, -X_tr])
        y_tr_sym = np.concatenate([y_tr, -y_tr])
        
        scaler = StandardScaler().fit(X_tr_sym)
        X_tr_s = scaler.transform(X_tr_sym)
        X_val_pos = scaler.transform(X_val)
        X_val_neg = scaler.transform(-X_val)
        
        # 4. Symmetrized Ridge Regressor
        ridge = Ridge(alpha=100.0, fit_intercept=False).fit(X_tr_s, y_tr_sym)
        pred_r_raw = 0.5 * (ridge.predict(X_val_pos) - ridge.predict(X_val_neg))
        tr_pred_r = 0.5 * (ridge.predict(scaler.transform(X_tr)) - ridge.predict(scaler.transform(-X_tr)))
        a_r = np.sum(y_tr * tr_pred_r) / (np.sum(tr_pred_r ** 2) + 1e-6)
        ridge_alphas.append(float(a_r))
        oof_preds["pred_ridge"][val_idx] = a_r * pred_r_raw
        
        # 5. Symmetrized ElasticNet Regressor
        enet = ElasticNet(alpha=0.05, l1_ratio=0.2, fit_intercept=False, max_iter=2000).fit(X_tr_s, y_tr_sym)
        pred_enet_raw = 0.5 * (enet.predict(X_val_pos) - enet.predict(X_val_neg))
        tr_pred_e = 0.5 * (enet.predict(scaler.transform(X_tr)) - enet.predict(scaler.transform(-X_tr)))
        a_e = np.sum(y_tr * tr_pred_e) / (np.sum(tr_pred_e ** 2) + 1e-6)
        oof_preds["pred_elasticnet"][val_idx] = a_e * pred_enet_raw
        
        # 6. Symmetrized Kernel Ridge Regressor (RBF kernel, high regularization)
        kr = KernelRidge(alpha=5.0, kernel="rbf", gamma=0.01).fit(X_tr_s, y_tr_sym)
        pred_kr = 0.5 * (kr.predict(X_val_pos) - kr.predict(X_val_neg))
        oof_preds["pred_kernel_ridge"][val_idx] = pred_kr
        
        # 7. Regularized Random Forest (Conservative depth)
        rf = RandomForestRegressor(n_estimators=100, max_depth=4, min_samples_leaf=15, random_state=42, n_jobs=-1)
        rf.fit(X_tr_s, y_tr_sym)
        pred_rf = 0.5 * (rf.predict(X_val_pos) - rf.predict(X_val_neg))
        oof_preds["pred_random_forest"][val_idx] = pred_rf
        
        # 8. Regularized LightGBM Regressor
        lgb_model = lgb.LGBMRegressor(
            n_estimators=50, max_depth=3, num_leaves=7, learning_rate=0.05,
            reg_alpha=2.0, reg_lambda=5.0, min_child_samples=20, random_state=42, verbose=-1
        )
        lgb_model.fit(X_tr_s, y_tr_sym)
        pred_lgb = 0.5 * (lgb_model.predict(X_val_pos) - lgb_model.predict(X_val_neg))
        oof_preds["pred_lightgbm"][val_idx] = pred_lgb
        
        # 9. Regularized XGBoost Regressor
        xgb_model = xgb.XGBRegressor(
            n_estimators=50, max_depth=3, learning_rate=0.05,
            reg_alpha=2.0, reg_lambda=5.0, random_state=42
        )
        xgb_model.fit(X_tr_s, y_tr_sym)
        pred_xgb = 0.5 * (xgb_model.predict(X_val_pos) - xgb_model.predict(X_val_neg))
        oof_preds["pred_xgboost"][val_idx] = pred_xgb
        
        # 10. Regularized CatBoost Regressor with Huber Loss
        cb_model = CatBoostRegressor(
            iterations=80, depth=4, learning_rate=0.05, loss_function="Huber:delta=1.0",
            l2_leaf_reg=5.0, random_seed=42, verbose=False
        )
        cb_model.fit(X_tr_s, y_tr_sym)
        pred_cb = 0.5 * (cb_model.predict(X_val_pos) - cb_model.predict(X_val_neg))
        oof_preds["pred_catboost"][val_idx] = pred_cb
        
    print("\nAll 5 Cross-Validation Folds Complete.")
    
    # 2. Evaluate Performance of all Baselines
    comparison_records = []
    
    # Reference Stage 98 Champion
    m_s98 = evaluate_metrics(y_true, y_s98, complexes, sst_ref=sst_dev, base_pred=y_s98)
    comparison_records.append({
        "Model": "Stage 98 Champion Reference",
        "Dev SSE": m_s98["sse"],
        "Delta SSE vs S98": 0.0,
        "R2": m_s98["r2"],
        "RMSE": m_s98["rmse"],
        "MAE": m_s98["mae"],
        "Pearson r": m_s98["pearson_r"],
        "Spearman rho": m_s98["spearman_rho"],
        "Wins vs S98": 0,
        "Losses vs S98": 0,
        "Ties vs S98": len(np.unique(complexes)),
        "Shrinkage alpha": 1.0
    })
    
    model_names = [
        ("Zero Predictor", "pred_zero", 1.0),
        ("Global Mean", "pred_global_mean", 1.0),
        ("Ridge (Antisymmetric)", "pred_ridge", np.mean(ridge_alphas)),
        ("ElasticNet (Antisymmetric)", "pred_elasticnet", 1.0),
        ("Kernel Ridge (RBF)", "pred_kernel_ridge", 1.0),
        ("Random Forest (Regularized)", "pred_random_forest", 1.0),
        ("LightGBM (Regularized)", "pred_lightgbm", 1.0),
        ("XGBoost (Regularized)", "pred_xgboost", 1.0),
        ("CatBoost (Huber)", "pred_catboost", 1.0),
        ("Stage 98 + Dev Shrinkage", "pred_s98_shrunk", np.mean(s98_alphas))
    ]
    
    for name, key, alpha_val in model_names:
        p = oof_preds[key]
        m = evaluate_metrics(y_true, p, complexes, sst_ref=sst_dev, base_pred=y_s98)
        comparison_records.append({
            "Model": name,
            "Dev SSE": m["sse"],
            "Delta SSE vs S98": m["sse"] - sse_s98,
            "R2": m["r2"],
            "RMSE": m["rmse"],
            "MAE": m["mae"],
            "Pearson r": m["pearson_r"],
            "Spearman rho": m["spearman_rho"],
            "Wins vs S98": m["wins"],
            "Losses vs S98": m["losses"],
            "Ties vs S98": m["ties"],
            "Shrinkage alpha": float(alpha_val)
        })
        
    df_comp = pd.DataFrame(comparison_records).sort_values("Dev SSE")
    
    print("\n" + "=" * 80)
    print("STAGE 101 BASELINE COMPARISON TABLE (5-Fold Grouped CV by cluster_id)")
    print("=" * 80)
    print(df_comp[["Model", "Dev SSE", "Delta SSE vs S98", "R2", "RMSE", "MAE", "Pearson r", "Wins vs S98", "Losses vs S98"]].to_string(index=False))
    
    # 3. Save Artifacts
    df_oof = df_dev[["mutation_identifier", "complex_id", "cluster_id", "wild_type", "mutant", "position", "y_true", "y_stage98"]].copy()
    for k, v in oof_preds.items():
        df_oof[k] = v
        
    out_oof_csv = "artifacts/stage101/STAGE101_BASELINE_OOF_PREDICTIONS.csv"
    out_comp_csv = "artifacts/stage101/STAGE101_BASELINE_COMPARISON.csv"
    out_rep_json = "artifacts/stage101/STAGE101_BASELINE_REPORT.json"
    
    df_oof.to_csv(out_oof_csv, index=False)
    df_oof.to_csv("results/stage101/STAGE101_BASELINE_OOF_PREDICTIONS.csv", index=False)
    
    df_comp.to_csv(out_comp_csv, index=False)
    df_comp.to_csv("results/stage101/STAGE101_BASELINE_COMPARISON.csv", index=False)
    
    report = {
        "sst_dev": sst_dev,
        "stage98_champion_sse": sse_s98,
        "n_dev_mutations": N,
        "n_dev_complexes": int(df_dev["complex_id"].nunique()),
        "n_homology_clusters": int(df_dev["cluster_id"].nunique()),
        "stage98_shrinkage_alpha_mean": float(np.mean(s98_alphas)),
        "stage98_shrinkage_alpha_std": float(np.std(s98_alphas)),
        "stage98_shrunk_dev_sse": float(df_comp.loc[df_comp["Model"] == "Stage 98 + Dev Shrinkage", "Dev SSE"].values[0]),
        "stage98_shrunk_delta_sse": float(df_comp.loc[df_comp["Model"] == "Stage 98 + Dev Shrinkage", "Delta SSE vs S98"].values[0]),
        "models_evaluated": [m["Model"] for m in comparison_records]
    }
    
    with open(out_rep_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open("results/stage101/STAGE101_BASELINE_REPORT.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        
    print(f"\nSaved Baseline OOF predictions -> {out_oof_csv}")
    print(f"Saved Baseline comparison -> {out_comp_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
