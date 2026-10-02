#!/usr/bin/env python3
"""
STAGE 99 - SCRIPT 13: 5-FOLD GROUPKFOLD OOF EVALUATION (MODELS A - F)
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate Candidate Model Families A - F using strict 5-fold GroupKFold by complex_id:
  - Development cohort: N = 1,180 mutations across 258 complexes
  - Target: Stage 98 Residual: R_s98 = y_true - y_stage98
  - Baseline References:
      * Stage 76 Dev SSE: 1281.9364
      * Stage 97 Dev SSE: 1281.6622
      * Stage 98 Dev SSE: 1278.3824 (Current Champion)
  - Candidate Model Families:
      * Model A: Regularized Linear Ensemble Operators (Ridge)
      * Model B: ElasticNet Ensemble Operator Decomposition
      * Model C: Conservative Symmetrized HGB
      * Model D: Small Antisymmetric MLP (tanh activation)
      * Model E: Low-Rank Ensemble Model (Truncated SVD + Ridge)
      * Model F: Stage 98 + Two-Tower Gated Ensemble Operator Transport
  - Exact Invariant Verification:
      * All models guarantee f(-D) = -f(D) and f(0) = 0 via odd projection.

Outputs:
  - results/stage99/STAGE99_OOF_PREDICTIONS.csv
  - results/stage99/STAGE99_MODEL_COMPARISON.csv
  - results/stage99/STAGE99_BOOTSTRAP_CI.csv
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
    print("STAGE 99 - SCRIPT 13: 5-FOLD GROUPKFOLD OOF EVALUATION")
    print("=" * 80)
    
    # 1. Load Data
    op_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    oof98_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof98_path), f"Missing {oof98_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof98 = pd.read_csv(oof98_path)
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    assert len(df_dev) == 1180, f"Expected 1180 dev rows, got {len(df_dev)}"
    
    y_true = df_oof98["y_true"].values
    y_s76 = df_oof98["y_stage76"].values
    y_s97 = df_oof98["y_stage97"].values
    y_s98 = df_oof98["y_stage98"].values
    res_s98 = df_oof98["residual_s98"].values
    complexes = df_dev["complex_id"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s76 = float(np.sum((y_true - y_s76) ** 2))
    sse_s97 = float(np.sum((y_true - y_s97) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    
    print(f"Loaded {len(df_dev)} development mutations across {len(np.unique(complexes))} complexes.")
    print(f"Stage 76 Dev SSE: {sse_s76:.4f}")
    print(f"Stage 97 Dev SSE: {sse_s97:.4f}")
    print(f"Stage 98 Dev SSE: {sse_s98:.4f} (Baseline Champion)")
    
    # Identify feature columns
    all_trans_cols = [c for c in df_dev.columns if c.startswith("trans_delta_") or c.startswith("inter_ens_")]
    ctx_cols = [c for c in df_dev.columns if c.startswith("ctx_") or c.startswith("z_local_")]
    
    print(f"Feature set: {len(all_trans_cols)} transition features, {len(ctx_cols)} context features.")
    
    X_trans = df_dev[all_trans_cols].values
    X_ctx = df_dev[ctx_cols].values
    
    # 2. Setup 5-fold GroupKFold by complex
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_trans, res_s98, groups=complexes))
    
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
        
        X_t_tr = X_trans[train_idx]
        y_r_tr = res_s98[train_idx]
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
        
        # Model A: Regularized Linear Ensemble Operators (Ridge)
        reg_a = Ridge(alpha=200.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        pred_a = 0.5 * (reg_a.predict(X_t_val_s_pos) - reg_a.predict(X_t_val_s_neg))
        oof_preds["pred_model_a"][val_idx] = pred_a
        
        # Model B: ElasticNet Ensemble Operator Decomposition
        reg_b = ElasticNet(alpha=0.08, l1_ratio=0.3, fit_intercept=False, max_iter=2000).fit(X_t_train_s, y_r_train_sym)
        pred_b = 0.5 * (reg_b.predict(X_t_val_s_pos) - reg_b.predict(X_t_val_s_neg))
        oof_preds["pred_model_b"][val_idx] = pred_b
        
        # Model C: Conservative HGB (Symmetrized odd projection)
        hgb = HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=35, l2_regularization=15.0, max_iter=35, random_state=42)
        hgb.fit(X_t_train_s, y_r_train_sym)
        pred_c = 0.5 * (hgb.predict(X_t_val_s_pos) - hgb.predict(X_t_val_s_neg))
        oof_preds["pred_model_c"][val_idx] = pred_c
        
        # Model D: Small Antisymmetric MLP (tanh activation, no bias)
        mlp = MLPRegressor(hidden_layer_sizes=(16,), activation='tanh', solver='adam', alpha=8.0, max_iter=300, random_state=42)
        mlp.fit(X_t_train_s, y_r_train_sym)
        pred_d = 0.5 * (mlp.predict(X_t_val_s_pos) - mlp.predict(X_t_val_s_neg))
        oof_preds["pred_model_d"][val_idx] = pred_d
        
        # Model E: Low-Rank Ensemble Model (SVD 8 components + Ridge)
        svd = TruncatedSVD(n_components=8, random_state=42).fit(X_t_train_s)
        X_t_train_svd = svd.transform(X_t_train_s)
        X_t_val_svd_pos = svd.transform(X_t_val_s_pos)
        X_t_val_svd_neg = svd.transform(X_t_val_s_neg)
        reg_e = Ridge(alpha=150.0, fit_intercept=False).fit(X_t_train_svd, y_r_train_sym)
        pred_e = 0.5 * (reg_e.predict(X_t_val_svd_pos) - reg_e.predict(X_t_val_svd_neg))
        oof_preds["pred_model_e"][val_idx] = pred_e
        
        # Model F: Two-Tower Gated Ensemble Operator Transport
        # Transition Tower: Ridge regularized on transition channels
        reg_f_t = Ridge(alpha=120.0, fit_intercept=False).fit(X_t_train_s, y_r_train_sym)
        f_t_val = 0.5 * (reg_f_t.predict(X_t_val_s_pos) - reg_f_t.predict(X_t_val_s_neg))
        
        # Context Tower: Predict magnitude scaling and quality gate
        ctx_reg = Ridge(alpha=250.0).fit(X_c_train_s, np.abs(y_r_train_sym))
        pred_ctx_scale = ctx_reg.predict(X_c_val_s)
        mean_scale = np.mean(ctx_reg.predict(X_c_train_s))
        g_ctx = np.clip(1.0 + 0.15 * (pred_ctx_scale - mean_scale) / (np.std(pred_ctx_scale) + 1e-6), 0.7, 1.4)
        
        # Quality modulation from Q_ensemble
        q_ens_val = df_dev.loc[val_idx, "ctx_qc_q_ensemble"].values
        g_q = np.clip(0.8 + 0.4 * q_ens_val, 0.7, 1.3)
        
        # Conservative transport shrinkage = 0.10
        pred_f = 0.10 * f_t_val * g_ctx * g_q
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
        "Delta SSE vs S98": sse_s76 - sse_s98,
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
        "Delta SSE vs S98": sse_s97 - sse_s98,
        "R2": 1.0 - (sse_s97 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s97) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s97))),
        "Pearson r": float(pearsonr(y_true, y_s97)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    # Baseline Stage 98 Champion
    records.append({
        "Model Family": "Stage 98 Champion",
        "Dev SSE": sse_s98,
        "Delta SSE vs S98": 0.0,
        "R2": 1.0 - (sse_s98 / sst_dev),
        "RMSE": float(np.sqrt(np.mean((y_true - y_s98) ** 2))),
        "MAE": float(np.mean(np.abs(y_true - y_s98))),
        "Pearson r": float(pearsonr(y_true, y_s98)[0]),
        "Wins": 0, "Losses": 0, "Ties": len(np.unique(complexes))
    })
    
    best_m_key = None
    best_sse = 999999.0
    
    for name, key in zip(models, m_keys):
        y_pred_total = y_s98 + oof_preds[key]
        res = y_true - y_pred_total
        sse = float(np.sum(res ** 2))
        delta = sse - sse_s98
        r2 = 1.0 - (sse / sst_dev)
        rmse = float(np.sqrt(np.mean(res ** 2)))
        mae = float(np.mean(np.abs(res)))
        r_val = float(pearsonr(y_true, y_pred_total)[0])
        
        # Complex wins/losses vs Stage 98
        wins = 0
        losses = 0
        ties = 0
        for c in np.unique(complexes):
            c_mask = complexes == c
            c_sse_98 = np.sum((y_true[c_mask] - y_s98[c_mask]) ** 2)
            c_sse_cand = np.sum((y_true[c_mask] - y_pred_total[c_mask]) ** 2)
            if c_sse_cand < c_sse_98 - 1e-5:
                wins += 1
            elif c_sse_cand > c_sse_98 + 1e-5:
                losses += 1
            else:
                ties += 1
                
        rec = {
            "Model Family": name,
            "Dev SSE": sse,
            "Delta SSE vs S98": delta,
            "R2": r2,
            "RMSE": rmse,
            "MAE": mae,
            "Pearson r": r_val,
            "Wins": wins,
            "Losses": losses,
            "Ties": ties
        }
        records.append(rec)
        
        if sse < best_sse:
            best_sse = sse
            best_m_key = key
            
    df_comp = pd.DataFrame(records)
    comp_path = "results/stage99/STAGE99_MODEL_COMPARISON.csv"
    df_comp.to_csv(comp_path, index=False)
    
    print("\nModel Comparison Table:")
    print(df_comp.to_string(index=False))
    
    # 4. Bootstrap CI for Best Model vs Stage 98
    print(f"\nRunning 2,000 Clustered Bootstraps for Best Model ({best_m_key})...")
    y_best = y_s98 + oof_preds[best_m_key]
    boot_res = cluster_bootstrap_ci(y_true, y_s98, y_best, complexes, n_boot=2000, seed=42)
    df_boot = pd.DataFrame([boot_res])
    boot_path = "results/stage99/STAGE99_BOOTSTRAP_CI.csv"
    df_boot.to_csv(boot_path, index=False)
    print(f"Bootstrap 95% CI for Delta SSE: [{boot_res['delta_sse_ci_low']:.4f}, {boot_res['delta_sse_ci_high']:.4f}] (mean: {boot_res['delta_sse_mean']:.4f})")
    
    # 5. Save Full OOF Predictions
    df_dev["y_true"] = y_true
    df_dev["y_stage76"] = y_s76
    df_dev["y_stage97"] = y_s97
    df_dev["y_stage98"] = y_s98
    df_dev["residual_s98"] = res_s98
    for key in m_keys:
        df_dev[key] = oof_preds[key]
    df_dev["y_stage99"] = y_best
    df_dev["residual_s99"] = y_true - y_best
    
    oof_out_path = "results/stage99/STAGE99_OOF_PREDICTIONS.csv"
    df_dev.to_csv(oof_out_path, index=False)
    print(f"\nSaved OOF predictions to {oof_out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
