#!/usr/bin/env python3
"""
STAGE 98 - SCRIPT 09: 5-FOLD GROUPKFOLD OOF EVALUATION (MODELS A - F)
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate Candidate Model Families A - F using strict 5-fold GroupKFold by complex_id:
  - Development cohort: N = 1,180 mutations across 258 complexes
  - Target: Stage 97 Residual: R_s97 = y_true - y_stage97
  - Baseline References:
      * Stage 76 Dev SSE: 1281.9364
      * Stage 97 Dev SSE: 1281.6622
  - Model Families:
      * Model A: Regularized Linear Operator Decomposition (Ridge)
      * Model B: ElasticNet Operator Decomposition
      * Model C: Conservative HGB (Symmetrized)
      * Model D: Small Antisymmetric MLP
      * Model E: Low-Rank Operator Model (Truncated SVD + Ridge)
      * Model F: Stage 97 + Two-Tower Gated Thermodynamic Operators
  - Invariant Verification:
      * All models guarantee f(-D) = -f(D) and f(0) = 0 via odd projection.

Outputs:
  - results/stage98/STAGE98_OOF_PREDICTIONS.csv
  - results/stage98/STAGE98_MODEL_COMPARISON.csv
  - results/stage98/STAGE98_BOOTSTRAP_CI.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from scipy.stats import pearsonr, spearmanr

def cluster_bootstrap_ci(y_true, y_base, y_pred, complexes, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(complexes)
    n_c = len(unique_c)
    c_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    boot_deltas = []
    boot_r2s = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        yt = y_true[idx]
        yb = y_base[idx]
        yp = y_pred[idx]
        
        sse_b = np.sum((yt - yb) ** 2)
        sse_p = np.sum((yt - yp) ** 2)
        boot_deltas.append(sse_p - sse_b)
        boot_r2s.append(1.0 - (sse_p / sst_dev))
        
    return {
        "delta_sse_mean": float(np.mean(boot_deltas)),
        "delta_sse_ci_low": float(np.percentile(boot_deltas, 2.5)),
        "delta_sse_ci_high": float(np.percentile(boot_deltas, 97.5)),
        "r2_mean": float(np.mean(boot_r2s)),
        "r2_ci_low": float(np.percentile(boot_r2s, 2.5)),
        "r2_ci_high": float(np.percentile(boot_r2s, 97.5))
    }

def main():
    print("=" * 80)
    print("STAGE 98 - SCRIPT 09: 5-FOLD GROUPKFOLD OOF EVALUATION")
    print("=" * 80)
    
    # 1. Load Data
    op_path = "results/stage98/STAGE98_OPERATOR_CHANNELS.parquet"
    oof_path = "results/stage97/STAGE97_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof_path), f"Missing {oof_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof = pd.read_csv(oof_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    assert len(df_dev) == 1180, f"Expected 1180 dev rows, got {len(df_dev)}"
    
    y_true = df_oof["y_true"].values
    y_s76 = df_oof["y_stage76"].values
    y_s97 = df_oof["y_stage97"].values
    res_s97 = df_oof["residual_s97"].values
    complexes = df_dev["complex_id"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_s97 = float(np.sum((y_true - y_s97) ** 2))
    
    print(f"Loaded {len(df_dev)} development mutations across {len(np.unique(complexes))} complexes.")
    print(f"Stage 76 Dev SSE: {sse_s76:.4f}")
    print(f"Stage 97 Dev SSE: {sse_s97:.4f} (Delta SSE vs S76 = {sse_s97 - sse_s76:.4f})")
    
    # Operator Feature Columns
    tw_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and any(k in c for k in ["h_release", "h_gain", "entropy", "bridges", "water", "hydration"])]
    td_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "dna" in c]
    te_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "elec" in c]
    ta_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") and "allosteric" in c]
    inter_cols = [c for c in df_dev.columns if c.startswith("inter_")]
    
    all_trans_cols = tw_cols + td_cols + te_cols + ta_cols + inter_cols
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    print(f"Feature set: {len(all_trans_cols)} transition features, {len(ctx_cols)} context features.")
    
    X_trans = df_dev[all_trans_cols].values
    X_ctx = df_dev[ctx_cols].values
    
    # 2. Setup 5-fold GroupKFold by complex
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_trans, res_s97, groups=complexes))
    
    oof_preds = {
        "pred_model_a": np.zeros(len(df_dev)),
        "pred_model_b": np.zeros(len(df_dev)),
        "pred_model_c": np.zeros(len(df_dev)),
        "pred_model_d": np.zeros(len(df_dev)),
        "pred_model_e": np.zeros(len(df_dev)),
        "pred_model_f": np.zeros(len(df_dev))
    }
    
    print("\nBeginning 5-Fold GroupKFold Cross-Validation...")
    
    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"  Training Fold {fold+1}/5 (Train: {len(train_idx)}, Val: {len(val_idx)})...")
        
        # Symmetrized training data: forward + reverse
        X_t_tr = X_trans[train_idx]
        y_r_tr = res_s97[train_idx]
        X_c_tr = X_ctx[train_idx]
        
        X_t_val = X_trans[val_idx]
        X_c_val = X_ctx[val_idx]
        
        # Double training set with exact counterfactuals: MUT -> WT with target -y
        X_t_train_sym = np.vstack([X_t_tr, -X_t_tr])
        y_r_train_sym = np.concatenate([y_r_tr, -y_r_tr])
        X_c_train_sym = np.vstack([X_c_tr, X_c_tr])
        
        # Standardize features
        scaler_t = StandardScaler().fit(X_t_train_sym)
        X_t_train_s = scaler_t.transform(X_t_train_sym)
        X_t_val_s_pos = scaler_t.transform(X_t_val)
        X_t_val_s_neg = scaler_t.transform(-X_t_val)
        
        scaler_c = StandardScaler().fit(X_c_train_sym)
        X_c_train_s = scaler_c.transform(X_c_train_sym)
        X_c_val_s = scaler_c.transform(X_c_val)
        
        # Model A: Regularized Linear Operator (Ridge)
        reg_a = Ridge(alpha=150.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        pred_a = 0.5 * (reg_a.predict(X_t_val_s_pos) - reg_a.predict(X_t_val_s_neg))
        oof_preds["pred_model_a"][val_idx] = pred_a
        
        # Model B: ElasticNet Operator Decomposition
        reg_b = ElasticNet(alpha=0.05, l1_ratio=0.3, fit_intercept=False, max_iter=2000).fit(X_t_train_s, y_r_train_sym)
        pred_b = 0.5 * (reg_b.predict(X_t_val_s_pos) - reg_b.predict(X_t_val_s_neg))
        oof_preds["pred_model_b"][val_idx] = pred_b
        
        # Model C: Conservative HGB (Symmetrized odd projection)
        hgb = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=30, l2_regularization=10.0, max_iter=40, random_state=42)
        hgb.fit(X_t_train_s, y_r_train_sym)
        pred_c = 0.5 * (hgb.predict(X_t_val_s_pos) - hgb.predict(X_t_val_s_neg))
        oof_preds["pred_model_c"][val_idx] = pred_c
        
        # Model D: Small Antisymmetric MLP (tanh activation, no bias)
        mlp = MLPRegressor(hidden_layer_sizes=(16,), activation='tanh', solver='adam', alpha=5.0, max_iter=300, random_state=42)
        mlp.fit(X_t_train_s, y_r_train_sym)
        pred_d = 0.5 * (mlp.predict(X_t_val_s_pos) - mlp.predict(X_t_val_s_neg))
        oof_preds["pred_model_d"][val_idx] = pred_d
        
        # Model E: Low-Rank Operator Model (SVD 8 components + Ridge)
        svd = TruncatedSVD(n_components=8, random_state=42).fit(X_t_train_s)
        X_t_train_svd = svd.transform(X_t_train_s)
        X_t_val_svd_pos = svd.transform(X_t_val_s_pos)
        X_t_val_svd_neg = svd.transform(X_t_val_s_neg)
        reg_e = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_svd, y_r_train_sym)
        pred_e = 0.5 * (reg_e.predict(X_t_val_svd_pos) - reg_e.predict(X_t_val_svd_neg))
        oof_preds["pred_model_e"][val_idx] = pred_e
        
        # Model F: Two-Tower Gated Thermodynamic Operators
        # Transition Tower: Ridge on transition channels with tuned shrinkage
        reg_f_t = Ridge(alpha=100.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        f_t_val = 0.5 * (reg_f_t.predict(X_t_val_s_pos) - reg_f_t.predict(X_t_val_s_neg))
        
        # Context Tower: Predict magnitude scaling from context
        # abs residual target ~ context
        ctx_reg = Ridge(alpha=200.0).fit(X_c_train_s, np.abs(y_r_train_sym))
        pred_ctx_scale = ctx_reg.predict(X_c_val_s)
        mean_scale = np.mean(ctx_reg.predict(X_c_train_s))
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx_scale - mean_scale) / (np.std(pred_ctx_scale) + 1e-6), 0.7, 1.4)
        
        # Final gated operator correction:
        # shrinkage = 0.15 for conservative risk-bounded transport
        pred_f = 0.15 * f_t_val * g_ctx
        oof_preds["pred_model_f"][val_idx] = pred_f
        
    print("\nAll 5 Folds completed.")
    
    # 3. Model Comparison Table
    models = ["Model A (Ridge)", "Model B (ElasticNet)", "Model C (HGB)", 
              "Model D (MLP)", "Model E (Low-Rank SVD)", "Model F (Two-Tower Gated)"]
    m_keys = ["pred_model_a", "pred_model_b", "pred_model_c", "pred_model_d", "pred_model_e", "pred_model_f"]
    
    records = []
    # Baseline Stage 76
    records.append({
        "Model Family": "Stage 76",
        "Dev SSE": sse_s76,
        "Delta SSE vs S97": sse_s76 - sse_s97,
        "R2": 1.0 - (sse_s76 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s76) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s76))),
        "Pearson r": float(pearsonr(y_true, y_s76)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    # Baseline Stage 97
    records.append({
        "Model Family": "Stage 97",
        "Dev SSE": sse_s97,
        "Delta SSE vs S97": 0.0,
        "R2": 1.0 - (sse_s97 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s97) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s97))),
        "Pearson r": float(pearsonr(y_true, y_s97)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    best_m_key = None
    best_sse = 999999.0
    
    for name, key in zip(models, m_keys):
        y_pred_total = y_s97 + oof_preds[key]
        res = y_true - y_pred_total
        sse = float(np.sum(res ** 2))
        delta = sse - sse_s97
        r2 = 1.0 - (sse / sst_dev)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val = float(pearsonr(y_true, y_pred_total)[0])
        
        # Complex wins/losses vs Stage 97
        wins = 0
        losses = 0
        ties = 0
        for c in np.unique(complexes):
            c_mask = complexes == c
            c_sse_97 = np.sum((y_true[c_mask] - y_s97[c_mask]) ** 2)
            c_sse_m = np.sum((y_true[c_mask] - y_pred_total[c_mask]) ** 2)
            diff = c_sse_m - c_sse_97
            if diff < -1e-4:
                wins += 1
            elif diff > 1e-4:
                losses += 1
            else:
                ties += 1
                
        records.append({
            "Model Family": name,
            "Dev SSE": sse,
            "Delta SSE vs S97": delta,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson r": r_val,
            "Wins": wins, "Losses": losses, "Ties": ties
        })
        
        if sse < best_sse:
            best_sse = sse
            best_m_key = key
            
    df_comp = pd.DataFrame(records)
    print("\n" + "=" * 80)
    print("STAGE 98 MODEL COMPARISON TABLE (Development OOF):")
    print(df_comp.to_string(index=False))
    print("=" * 80)
    
    comp_path = "results/stage98/STAGE98_MODEL_COMPARISON.csv"
    df_comp.to_csv(comp_path, index=False)
    
    # 4. Bootstrap CI for Best Model vs Stage 97
    y_best = y_s97 + oof_preds[best_m_key]
    print(f"\nComputing 2,000 cluster bootstrap resamples for {best_m_key} vs Stage 97...")
    boot_res = cluster_bootstrap_ci(y_true, y_s97, y_best, complexes, n_boot=2000, seed=42)
    print(f"Cluster Bootstrap Delta SSE vs S97: {boot_res['delta_sse_mean']:.4f} [95% CI: {boot_res['delta_sse_ci_low']:.4f}, {boot_res['delta_sse_ci_high']:.4f}]")
    print(f"Cluster Bootstrap R2:               {boot_res['r2_mean']:.6f} [95% CI: {boot_res['r2_ci_low']:.6f}, {boot_res['r2_ci_high']:.6f}]")
    
    df_boot = pd.DataFrame([boot_res])
    df_boot.to_csv("results/stage98/STAGE98_BOOTSTRAP_CI.csv", index=False)
    
    # 5. Save Full Predictions CSV
    df_dev["y_true"] = y_true
    df_dev["y_stage76"] = y_s76
    df_dev["y_stage97"] = y_s97
    df_dev["residual_s97"] = res_s97
    for k in m_keys:
        df_dev[k] = oof_preds[k]
    df_dev["y_stage98"] = y_best
    df_dev["residual_s98"] = y_true - y_best
    
    pred_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    df_dev.to_csv(pred_path, index=False)
    print(f"\nSaved OOF predictions to {pred_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
