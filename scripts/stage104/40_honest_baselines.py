#!/usr/bin/env python3
"""
STAGE 104 - STEP 40: HONEST BASELINE EVALUATION ON TRAINING POOL T & LOCKED HOLDOUT H
Author: Antigravity AI
Date: October 2026

Mission:
Compute honest, uncontaminated baseline numbers across non-homologous data:
  a. Portable Stage98 retrained on T, 5-fold GroupKFold by cluster_30 on T: SSE, R², MAE, RMSE.
  b. Portable Stage98 scored ONCE on locked Holdout H (governance access #1 of 3).
  c. Trivial baselines on H:
     - Global mean of T
     - Per-source mean of T
     - Ridge on simple physicochemical features
     - LightGBM on simple physicochemical features
  d. Variance decomposition on T and H:
     - Between-complex vs within-complex share of SST
     - Oracle complex-mean R² (upper bound for complex-offset models)
  e. Experimental label-noise ceiling from replicate standard deviations.
Outputs:
  - results/stage104/STAGE104_HONEST_BASELINES_TABLE.csv
  - results/stage104/STAGE104_VARIANCE_DECOMPOSITION.csv
  - results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json (updated to access_count = 1)
  - results/stage104/STAGE104_STEP5_SUMMARY.json
"""

import os
import json
import time
import hashlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

class PortableStage98:
    """
    Two-Tower Gated Thermodynamic Operator Model:
      - Transition Tower: Antisymmetric regularized Ridge regression (odd projection)
      - Context Tower: Gating multiplier on perturbation amplitude
    """
    def __init__(self, trans_alpha=100.0, ctx_alpha=200.0, gate_min=0.7, gate_max=1.4):
        self.trans_alpha = trans_alpha
        self.ctx_alpha = ctx_alpha
        self.gate_min = gate_min
        self.gate_max = gate_max
        self.scaler_trans = StandardScaler()
        self.scaler_ctx = StandardScaler()
        self.reg_trans = Ridge(alpha=self.trans_alpha, fit_intercept=False)
        self.reg_ctx = Ridge(alpha=self.ctx_alpha, fit_intercept=True)
        self.mean_ctx = 0.0
        self.std_ctx = 1.0

    def fit(self, X_trans, X_ctx, y):
        # 1. Fit Transition Tower with Antisymmetry
        Xs_t = self.scaler_trans.fit_transform(X_trans)
        # Symmetrized training: include reverse counterfactuals (-X, -y)
        X_sym = np.vstack([Xs_t, -Xs_t])
        y_sym = np.concatenate([y, -y])
        self.reg_trans.fit(X_sym, y_sym)
        
        # 2. Fit Context Tower on absolute magnitudes
        Xs_c = self.scaler_ctx.fit_transform(X_ctx)
        self.reg_ctx.fit(Xs_c, np.abs(y))
        pred_ctx = self.reg_ctx.predict(Xs_c)
        self.mean_ctx = float(np.mean(pred_ctx))
        self.std_ctx = float(np.std(pred_ctx)) if np.std(pred_ctx) > 1e-6 else 1.0
        return self

    def predict(self, X_trans, X_ctx):
        # Exact antisymmetric odd projection: 0.5 * (f(X) - f(-X))
        Xs_pos = self.scaler_trans.transform(X_trans)
        Xs_neg = self.scaler_trans.transform(-X_trans)
        f_trans = 0.5 * (self.reg_trans.predict(Xs_pos) - self.reg_trans.predict(Xs_neg))
        
        # Context Gating
        Xs_c = self.scaler_ctx.transform(X_ctx)
        pred_c = self.reg_ctx.predict(Xs_c)
        gate = np.clip(1.0 + 0.15 * (pred_c - self.mean_ctx) / self.std_ctx, self.gate_min, self.gate_max)
        
        return f_trans * gate

def variance_decomposition(y, complexes):
    sst = float(np.sum((y - np.mean(y))**2))
    unique_c = np.unique(complexes)
    
    ssw = 0.0
    ssb = 0.0
    y_grand = np.mean(y)
    
    for c in unique_c:
        mask = (complexes == c)
        y_c = y[mask]
        n_c = len(y_c)
        mean_c = np.mean(y_c)
        ssb += n_c * (mean_c - y_grand)**2
        ssw += np.sum((y_c - mean_c)**2)
        
    return {
        "sst": sst,
        "ssb_between": ssb,
        "ssw_within": ssw,
        "between_share_pct": (ssb / sst) * 100.0 if sst > 0 else 0.0,
        "within_share_pct": (ssw / sst) * 100.0 if sst > 0 else 0.0,
        "oracle_r2": (ssb / sst) if sst > 0 else 0.0
    }

def main():
    print("=" * 80)
    print("STAGE 104 - STEP 40: HONEST BASELINE EVALUATION (T & H)")
    print("=" * 80)
    
    os.makedirs("results/stage104", exist_ok=True)
    
    # 1. Load Training Pool T
    t_feat_path = "artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet"
    assert os.path.exists(t_feat_path), f"Missing {t_feat_path}"
    df_t = pd.read_parquet(t_feat_path)
    
    y_t = df_t['ddg_mean'].values
    complexes_t = df_t['pdb_id'].values
    clusters_t = df_t['cluster_30'].values
    sst_t = float(np.sum((y_t - np.mean(y_t))**2))
    
    trans_cols = [c for c in df_t.columns if c.startswith('trans_') or c.startswith('inter_')]
    ctx_cols = [c for c in df_t.columns if c.startswith('ctx_')]
    simple_cols = [
        'trans_delta_volume', 'trans_delta_charge', 'trans_delta_donors',
        'trans_delta_acceptors', 'trans_delta_hbond_capacity', 'trans_delta_hydropathy'
    ]
    
    print(f"Training Pool T: N={len(df_t)} mutations across {len(np.unique(complexes_t))} complexes in {len(np.unique(clusters_t))} clusters.")
    print(f"Features: Trans={len(trans_cols)}, Ctx={len(ctx_cols)}, Simple={len(simple_cols)}")
    
    X_trans_t = df_t[trans_cols].values
    X_ctx_t = df_t[ctx_cols].values
    X_simple_t = df_t[simple_cols].values
    
    # 2. Part a: Portable Stage 98 Grouped 5-Fold CV on T (by cluster_30)
    print("\n--- Running 5-Fold GroupKFold CV on Training Pool T (grouped by cluster_30) ---")
    gkf = GroupKFold(n_splits=5)
    oof_preds_s98 = np.zeros(len(df_t))
    
    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_trans_t, y_t, groups=clusters_t), 1):
        m = PortableStage98(trans_alpha=100.0, ctx_alpha=200.0)
        m.fit(X_trans_t[train_idx], X_ctx_t[train_idx], y_t[train_idx])
        oof_preds_s98[val_idx] = m.predict(X_trans_t[val_idx], X_ctx_t[val_idx])
        
    sse_t_s98 = float(np.sum((y_t - oof_preds_s98)**2))
    r2_t_s98 = float(1.0 - (sse_t_s98 / sst_t))
    mae_t_s98 = float(np.mean(np.abs(y_t - oof_preds_s98)))
    rmse_t_s98 = float(np.sqrt(np.mean((y_t - oof_preds_s98)**2)))
    
    print(f"Portable Stage 98 (Grouped CV on T):")
    print(f"  SSE:  {sse_t_s98:.4f} (SST = {sst_t:.4f})")
    print(f"  R²:   {r2_t_s98:.6f}")
    print(f"  MAE:  {mae_t_s98:.4f} kcal/mol")
    print(f"  RMSE: {rmse_t_s98:.4f} kcal/mol")
    
    # 3. Train Full Model on T for Evaluation on Holdout H
    print("\n--- Training Full Portable Stage 98 Model on 100% of Training Pool T ---")
    full_stage98 = PortableStage98(trans_alpha=100.0, ctx_alpha=200.0)
    full_stage98.fit(X_trans_t, X_ctx_t, y_t)
    
    # Also train simple baselines on T
    scaler_simple = StandardScaler().fit(X_simple_t)
    reg_simple_ridge = Ridge(alpha=100.0).fit(scaler_simple.transform(X_simple_t), y_t)
    lgbm_simple = LGBMRegressor(n_estimators=50, max_depth=3, learning_rate=0.05, random_state=42, verbose=-1)
    lgbm_simple.fit(X_simple_t, y_t)
    
    # Per-source mean mapping
    source_means_t = df_t.groupby('sources')['ddg_mean'].mean().to_dict()
    global_mean_t = float(np.mean(y_t))
    
    # 4. Generate Predictions on Holdout H (unlabeled)
    h_feat_path = "artifacts/stage104/STAGE104_PORTABLE_FEATURES_H.parquet"
    assert os.path.exists(h_feat_path), f"Missing {h_feat_path}"
    df_h_unlabeled = pd.read_parquet(h_feat_path)
    print(f"Loaded Holdout H Unlabeled: {len(df_h_unlabeled)} mutations across {df_h_unlabeled['pdb_id'].nunique()} complexes.")
    
    X_trans_h = df_h_unlabeled[trans_cols].values
    X_ctx_h = df_h_unlabeled[ctx_cols].values
    X_simple_h = df_h_unlabeled[simple_cols].values
    
    pred_h_s98 = full_stage98.predict(X_trans_h, X_ctx_h)
    pred_h_global_mean = np.full(len(df_h_unlabeled), global_mean_t)
    pred_h_source_mean = np.array([source_means_t.get(s, global_mean_t) for s in df_h_unlabeled['sources']])
    pred_h_simple_ridge = reg_simple_ridge.predict(scaler_simple.transform(X_simple_h))
    pred_h_simple_lgbm = lgbm_simple.predict(X_simple_h)
    
    # 5. Part b: UNLOCK HOLDOUT H LABELS (Strict Single-Use Access)
    print("\n" + "=" * 50)
    print("FIREWALL CHECK: ACCESSING LOCKED HOLDOUT H LABELS (RUN 1 OF 3)")
    gov_path = "results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json"
    with open(gov_path, "r") as f:
        gov = json.load(f)
        
    assert gov["access_count"] < gov["max_budget"], f"Holdout H budget exhausted! ({gov['access_count']} / {gov['max_budget']})"
    
    labels_path = "artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet"
    current_hash = sha256_file(labels_path)
    assert current_hash == gov["labels_sha256"], "Holdout H labels file integrity violation (hash mismatch)!"
    print(f"Cryptographic hash verified: {current_hash[:16]}... [PASSED]")
    
    # Read labels
    df_h_labels = pd.read_parquet(labels_path)
    y_h = df_h_labels['ddg_mean'].values
    complexes_h = df_h_labels['pdb_id'].values
    sst_h = float(np.sum((y_h - np.mean(y_h))**2))
    
    # Increment governance counter
    gov["access_count"] += 1
    gov["access_log"].append({
        "access_index": gov["access_count"],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evaluator": "scripts/stage104/40_honest_baselines.py",
        "description": "Step 5 honest baseline evaluation on locked Holdout H"
    })
    with open(gov_path, "w") as f:
        json.dump(gov, f, indent=2)
    print(f"Governance counter incremented: Access Count = {gov['access_count']} / {gov['max_budget']}")
    print("=" * 50)
    
    # 6. Score All Models on Holdout H
    def score_preds(y_true, y_pred, sst_ref):
        sse = float(np.sum((y_true - y_pred)**2))
        r2 = float(1.0 - sse / sst_ref)
        mae = float(np.mean(np.abs(y_true - y_pred)))
        rmse = float(np.sqrt(np.mean((y_true - y_pred)**2)))
        return sse, r2, mae, rmse

    models_on_h = {
        "Portable Stage98 (Two-Tower Operators)": pred_h_s98,
        "Trivial Baseline 1: Global Mean (T mean)": pred_h_global_mean,
        "Trivial Baseline 2: Per-Source Mean": pred_h_source_mean,
        "Trivial Baseline 3: Ridge (Simple Physico-chemical)": pred_h_simple_ridge,
        "Trivial Baseline 4: LightGBM (Simple Physico-chemical)": pred_h_simple_lgbm
    }
    
    results_records = []
    
    # Row 1: Stage98 on T (Grouped CV)
    results_records.append({
        "Model": "Portable Stage98 (Retrained on T, Grouped CV)",
        "Cohort": "Training Pool T (OOF)",
        "N": len(df_t),
        "SSE": round(sse_t_s98, 4),
        "SST": round(sst_t, 4),
        "R2": round(r2_t_s98, 6),
        "MAE": round(mae_t_s98, 4),
        "RMSE": round(rmse_t_s98, 4)
    })
    
    # Rows on Holdout H
    for name, preds in models_on_h.items():
        sse, r2, mae, rmse = score_preds(y_h, preds, sst_h)
        results_records.append({
            "Model": name,
            "Cohort": "Locked Holdout H",
            "N": len(df_h_labels),
            "SSE": round(sse, 4),
            "SST": round(sst_h, 4),
            "R2": round(r2, 6),
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4)
        })
        
    df_results = pd.DataFrame(results_records)
    print("\n" + "=" * 90)
    print("HONEST BASELINE NUMBERS TABLE (STAGE 104):")
    print(df_results.to_string(index=False))
    print("=" * 90)
    
    table_csv = "results/stage104/STAGE104_HONEST_BASELINES_TABLE.csv"
    df_results.to_csv(table_csv, index=False)
    print(f"Saved: {table_csv}")
    
    # 7. Part d: Variance Decomposition on T and H
    var_t = variance_decomposition(y_t, complexes_t)
    var_h = variance_decomposition(y_h, complexes_h)
    
    var_records = [
        {
            "Cohort": "Training Pool T",
            "N_mutations": len(df_t),
            "N_complexes": int(len(np.unique(complexes_t))),
            "Total_SST": round(var_t["sst"], 4),
            "Between_Complex_SSB": round(var_t["ssb_between"], 4),
            "Between_Complex_Share_Pct": round(var_t["between_share_pct"], 2),
            "Within_Complex_SSW": round(var_t["ssw_within"], 4),
            "Within_Complex_Share_Pct": round(var_t["within_share_pct"], 2),
            "Oracle_Complex_Mean_R2": round(var_t["oracle_r2"], 6)
        },
        {
            "Cohort": "Locked Holdout H",
            "N_mutations": len(df_h_labels),
            "N_complexes": int(len(np.unique(complexes_h))),
            "Total_SST": round(var_h["sst"], 4),
            "Between_Complex_SSB": round(var_h["ssb_between"], 4),
            "Between_Complex_Share_Pct": round(var_h["between_share_pct"], 2),
            "Within_Complex_SSW": round(var_h["ssw_within"], 4),
            "Within_Complex_Share_Pct": round(var_h["within_share_pct"], 2),
            "Oracle_Complex_Mean_R2": round(var_h["oracle_r2"], 6)
        }
    ]
    df_var = pd.DataFrame(var_records)
    print("\n" + "=" * 90)
    print("VARIANCE DECOMPOSITION (BETWEEN-COMPLEX VS WITHIN-COMPLEX SHARE):")
    print(df_var.to_string(index=False))
    print("=" * 90)
    
    var_csv = "results/stage104/STAGE104_VARIANCE_DECOMPOSITION.csv"
    df_var.to_csv(var_csv, index=False)
    print(f"Saved: {var_csv}")
    
    # 8. Part e: Label-Noise Ceiling from Replicate SD
    df_all_pool = pd.read_parquet("artifacts/stage104/STAGE104_ALL_LABELED_POOL.parquet")
    reps = df_all_pool[df_all_pool['n_replicates'] > 1]
    mean_rep_sd = float(reps['ddg_std'].mean())
    median_rep_sd = float(reps['ddg_std'].median())
    noise_var = float(np.mean(reps['ddg_std'].values**2))
    
    var_yt = float(np.var(y_t, ddof=1))
    var_yh = float(np.var(y_h, ddof=1))
    
    ceiling_r2_t = float(1.0 - noise_var / var_yt)
    ceiling_r2_h = float(1.0 - noise_var / var_yh)
    
    print("\n" + "=" * 60)
    print("LABEL-NOISE CEILING AUDIT:")
    print(f"  Replicate mutations:    {len(reps)} / {len(df_all_pool)}")
    print(f"  Mean replicate SD:      {mean_rep_sd:.4f} kcal/mol")
    print(f"  Median replicate SD:    {median_rep_sd:.4f} kcal/mol")
    print(f"  Replicate noise var:    {noise_var:.4f} (kcal/mol)²")
    print(f"  Theoretical Max R² (T): {ceiling_r2_t:.4f}")
    print(f"  Theoretical Max R² (H): {ceiling_r2_h:.4f}")
    print("=" * 60)
    
    # Save Step 5 summary JSON
    step5_summary = {
        "step": "STEP 5 — Honest baseline numbers",
        "results_table": results_records,
        "variance_decomposition": var_records,
        "label_noise_ceiling": {
            "mean_replicate_sd": mean_rep_sd,
            "median_replicate_sd": median_rep_sd,
            "noise_variance": noise_var,
            "max_achievable_r2_t": ceiling_r2_t,
            "max_achievable_r2_h": ceiling_r2_h
        }
    }
    with open("results/stage104/STAGE104_STEP5_SUMMARY.json", "w") as f:
        json.dump(step5_summary, f, indent=2)
    print("Saved results/stage104/STAGE104_STEP5_SUMMARY.json")

if __name__ == '__main__':
    main()
