#!/usr/bin/env python3
"""
STAGE 109 - STEP 4: ONE PRE-SPECIFIED MODEL VARIANT (WITHIN-COMPLEX CENTERED RIDGE)
Author: Antigravity AI
Date: October 2026

Mission:
Train Ridge on within-complex-centered targets and within-complex-centered features:
  - Center targets and features using training-fold complexes only:
      tilde{y}_{c, i} = y_{c, i} - bar{y}_c
      tilde{x}_{c, i} = x_{c, i} - bar{x}_c
  - Predict deviations using Ridge (alpha chosen by inner CV).
  - Use the global training mean as the complex offset for validation predictions:
      hat{y}_{v, i} = bar{y}_{global, train} + hat{tilde{y}}_{v, i}
  - Compare with raw Ridge under the Stage 108 protocol (5 repeats x 5 folds, single-linkage 30% groups).
  - Paired complex-level bootstrap (2,000 resamples).
  - Report relative error, within-complex Spearman, and whether the paired difference excludes zero.

Outputs:
  - results/stage109/STAGE109_CENTERED_RIDGE.json
  - results/stage109/STAGE109_CENTERED_RIDGE_TABLE.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def compute_within_complex_spearman(df, pred_col, min_muts=4):
    corrs = []
    for c, grp in df.groupby("complex_id"):
        if len(grp) >= min_muts:
            yt = grp["y_true"].values
            yp = grp[pred_col].values
            if np.std(yt) > 1e-8 and np.std(yp) > 1e-8:
                r, _ = spearmanr(yt, yp)
                if not np.isnan(r):
                    corrs.append(r)
    return float(np.mean(corrs)) if corrs else 0.0

def inner_cv_ridge(X_tr, y_tr, groups_tr, alphas=np.logspace(0, 5, 20)):
    unique_groups = np.unique(groups_tr)
    if len(unique_groups) < 3:
        return 100.0
    rng = np.random.RandomState(42)
    shuffled = rng.permutation(unique_groups)
    inner_folds = np.array_split(shuffled, 3)
    
    best_alpha = 100.0
    best_loss = 1e9
    
    for alpha in alphas:
        losses = []
        for val_g in inner_folds:
            val_mask = np.isin(groups_tr, val_g)
            tr_mask = ~val_mask
            if tr_mask.sum() == 0 or val_mask.sum() == 0:
                continue
            m = Ridge(alpha=alpha, fit_intercept=False).fit(X_tr[tr_mask], y_tr[tr_mask])
            pred = m.predict(X_tr[val_mask])
            loss = np.sum((y_tr[val_mask] - pred)**2)
            losses.append(loss)
        mean_loss = np.mean(losses) if losses else 1e9
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_alpha = alpha
    return best_alpha

def paired_complex_bootstrap_diff(df, col_a, col_b, n_boot=2000, seed=42):
    """
    Computes paired bootstrap difference: Model A (Centered) - Model B (Raw Ridge).
    """
    rng = np.random.RandomState(seed)
    unique_c = np.unique(df["complex_id"].values)
    n_c = len(unique_c)
    c_indices = {c: np.where(df["complex_id"].values == c)[0] for c in unique_c}
    
    diff_rel = []
    diff_mse = []
    diff_rho = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        sub = df.iloc[idx]
        yt = sub["y_true"].values
        ya = sub[col_a].values
        yb = sub[col_b].values
        
        sst = np.sum((yt - np.mean(yt))**2)
        if sst < 1e-8:
            continue
            
        rel_a = np.sum((yt - ya)**2) / sst
        rel_b = np.sum((yt - yb)**2) / sst
        diff_rel.append(rel_a - rel_b)
        
        diff_mse.append(np.mean((yt - ya)**2) - np.mean((yt - yb)**2))
        
        rho_a = compute_within_complex_spearman(sub, col_a, min_muts=4)
        rho_b = compute_within_complex_spearman(sub, col_b, min_muts=4)
        diff_rho.append(rho_a - rho_b)
        
    def summarize(arr):
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
            "excludes_zero": bool((np.percentile(arr, 2.5) > 0.0) or (np.percentile(arr, 97.5) < 0.0)),
            "p_val": float(np.mean(np.array(arr) > 0.0))
        }
        
    return {
        "diff_rel_error": summarize(diff_rel),
        "diff_mse": summarize(diff_mse),
        "diff_within_spearman": summarize(diff_rho)
    }

def main():
    print("=" * 80)
    print("STAGE 109 - STEP 4: PRE-SPECIFIED WITHIN-COMPLEX CENTERED RIDGE")
    print("=" * 80)
    
    os.makedirs("results/stage109", exist_ok=True)
    
    # 1. Load Pool Data & Cluster Mapping
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dev_feats = pd.read_parquet("artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet")
    df_t = pd.read_parquet("artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet")
    df_cl = pd.read_csv("artifacts/stage108/stage108_complex_to_cluster_30.csv")
    
    feat_cols = list(df_dev_feats.columns)
    cpx_to_cl = dict(zip(df_cl["complex_id"], df_cl["cluster_id"]))
    
    dev_df = pd.DataFrame({
        "mut_key": df_dev["canon_key"].values,
        "complex_id": df_dev["complex_id"].str.upper().values,
        "y_true": df_dev["y_true"].values
    })
    for c in feat_cols:
        dev_df[c] = df_dev_feats[c].values
        
    t_df = pd.DataFrame({
        "mut_key": df_t["mut_key"].values,
        "complex_id": df_t["pdb_id"].str.upper().values,
        "y_true": df_t["ddg_mean"].values
    })
    for c in feat_cols:
        t_df[c] = df_t[c].values
        
    df_pool = pd.concat([dev_df, t_df], ignore_index=True)
    df_pool["cluster_id"] = [cpx_to_cl[c] for c in df_pool["complex_id"]]
    
    N_total = len(df_pool)
    unique_complexes = df_pool["complex_id"].values
    y = df_pool["y_true"].values
    groups = df_pool["cluster_id"].values
    unique_clusters = np.array(sorted(df_pool["cluster_id"].unique()))
    
    X_raw = df_pool[feat_cols].values
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    
    print(f"Loaded {N_total} mutations across {df_pool['complex_id'].nunique()} complexes in {len(unique_clusters)} clusters.")
    
    # 2. Setup 5 Repeats x 5 Folds Protocol
    seeds = [42, 101, 2024, 777, 999]
    n_repeats = len(seeds)
    n_splits = 5
    
    preds_raw_ridge = np.zeros((n_repeats, N_total))
    preds_centered_ridge = np.zeros((n_repeats, N_total))
    preds_global_mean = np.zeros((n_repeats, N_total))
    
    print(f"\nTraining Raw Ridge vs Centered Ridge across {n_repeats} repeats of {n_splits}-fold CV...")
    
    for r_idx, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        shuffled_cl = rng.permutation(unique_clusters)
        cl_folds = np.array_split(shuffled_cl, n_splits)
        
        for k in range(n_splits):
            val_clusters = set(cl_folds[k])
            val_mask = np.isin(groups, list(val_clusters))
            tr_mask = ~val_mask
            
            va_idx = np.where(val_mask)[0]
            tr_idx = np.where(tr_mask)[0]
            
            y_tr = y[tr_idx]
            groups_tr = groups[tr_idx]
            cpx_tr = unique_complexes[tr_idx]
            cpx_va = unique_complexes[va_idx]
            
            # Global training mean baseline
            global_mean_tr = np.mean(y_tr)
            preds_global_mean[r_idx, va_idx] = global_mean_tr
            
            # --- Model A: Raw Ridge ---
            scaler_raw = StandardScaler()
            X_tr_s = scaler_raw.fit_transform(X_raw[tr_idx])
            X_va_s = scaler_raw.transform(X_raw[va_idx])
            alpha_raw = inner_cv_ridge(X_tr_s, y_tr, groups_tr)
            m_raw = Ridge(alpha=alpha_raw, fit_intercept=True).fit(X_tr_s, y_tr)
            preds_raw_ridge[r_idx, va_idx] = m_raw.predict(X_va_s)
            
            # --- Model B: Within-Complex Centered Ridge ---
            # Compute within-complex means on training fold only
            # For each complex in training fold: center y and center X
            y_tr_centered = np.zeros_like(y_tr)
            X_tr_centered = np.zeros_like(X_raw[tr_idx])
            
            for c in np.unique(cpx_tr):
                c_mask = cpx_tr == c
                y_tr_centered[c_mask] = y_tr[c_mask] - np.mean(y_tr[c_mask])
                X_tr_centered[c_mask] = X_raw[tr_idx][c_mask] - np.mean(X_raw[tr_idx][c_mask], axis=0, keepdims=True)
                
            # Scale centered features
            scaler_cent = StandardScaler(with_mean=False) # already centered
            X_tr_cent_s = scaler_cent.fit_transform(X_tr_centered)
            
            alpha_cent = inner_cv_ridge(X_tr_cent_s, y_tr_centered, groups_tr)
            m_cent = Ridge(alpha=alpha_cent, fit_intercept=False).fit(X_tr_cent_s, y_tr_centered)
            
            # For validation complexes: center features by validation complex feature mean
            X_va_centered = np.zeros_like(X_raw[va_idx])
            for c in np.unique(cpx_va):
                c_mask = cpx_va == c
                X_va_centered[c_mask] = X_raw[va_idx][c_mask] - np.mean(X_raw[va_idx][c_mask], axis=0, keepdims=True)
                
            X_va_cent_s = scaler_cent.transform(X_va_centered)
            pred_deviations_va = m_cent.predict(X_va_cent_s)
            
            # Add global training mean offset
            preds_centered_ridge[r_idx, va_idx] = global_mean_tr + pred_deviations_va
            
    # Average predictions across repeats
    df_pool["pred_global_mean"] = np.mean(preds_global_mean, axis=0)
    df_pool["pred_raw_ridge"] = np.mean(preds_raw_ridge, axis=0)
    df_pool["pred_centered_ridge"] = np.mean(preds_centered_ridge, axis=0)
    
    # 3. Compute Headline Metrics
    cohort_mean = float(np.mean(y))
    cohort_sst = float(np.sum((y - cohort_mean)**2))
    
    models = [
        ("Global Mean Baseline", "pred_global_mean"),
        ("Raw Ridge (Stage 108 Protocol)", "pred_raw_ridge"),
        ("Within-Complex Centered Ridge", "pred_centered_ridge")
    ]
    
    rows = []
    for name, col in models:
        yp = df_pool[col].values
        sse = float(np.sum((y - yp)**2))
        mse = float(np.mean((y - yp)**2))
        rel_err = sse / cohort_sst
        sp = compute_within_complex_spearman(df_pool, col, min_muts=4)
        
        rows.append({
            "Model": name,
            "SSE": round(sse, 2),
            "Relative_Error": round(rel_err, 4),
            "MSE": round(mse, 4),
            "Within_Complex_Spearman": round(sp, 4)
        })
        
    df_table = pd.DataFrame(rows)
    print("\nMODEL PERFORMANCE COMPARISON (5 Repeats x 5 Folds, N=1,841):")
    print(df_table.to_string(index=False))
    
    # 4. Paired Complex Bootstrap vs Raw Ridge
    print("\nComputing 2,000 paired complex-level bootstrap resamples (Centered Ridge - Raw Ridge)...")
    boot_diff = paired_complex_bootstrap_diff(df_pool, "pred_centered_ridge", "pred_raw_ridge", n_boot=2000, seed=42)
    
    d_rel = boot_diff["diff_rel_error"]
    d_mse = boot_diff["diff_mse"]
    d_rho = boot_diff["diff_within_spearman"]
    
    print("\nPAIRED DIFFERENCE RESULTS (Centered Ridge - Raw Ridge, 95% CI):")
    print(f"  Delta Relative Error:   {d_rel['mean']:+.6f} [95% CI: {d_rel['ci_low']:+.6f}, {d_rel['ci_high']:+.6f}] (Excludes zero: {d_rel['excludes_zero']})")
    print(f"  Delta MSE:              {d_mse['mean']:+.6f} [95% CI: {d_mse['ci_low']:+.6f}, {d_mse['ci_high']:+.6f}] (Excludes zero: {d_mse['excludes_zero']})")
    print(f"  Delta Within-Spearman:  {d_rho['mean']:+.6f} [95% CI: {d_rho['ci_low']:+.6f}, {d_rho['ci_high']:+.6f}] (Excludes zero: {d_rho['excludes_zero']})")
    
    beats_raw = (d_rel["ci_high"] < 0.0)
    verdict = (
        f"Does the centered variant beat raw Ridge? "
        f"{'YES' if beats_raw else 'NO'}. "
        f"The paired difference in relative error is {d_rel['mean']:+.4f} [95% CI: {d_rel['ci_low']:+.4f}, {d_rel['ci_high']:+.4f}], "
        f"{'which strictly excludes zero' if d_rel['excludes_zero'] else 'which DOES NOT exclude zero (CI spans zero)'}."
    )
    print(f"\nVerdict: {verdict}\n")
    
    # Also compute paired bootstrap of Centered Ridge vs Global Mean
    boot_vs_mean = paired_complex_bootstrap_diff(df_pool, "pred_centered_ridge", "pred_global_mean", n_boot=2000, seed=42)
    
    out_dict = {
        "step": "STAGE109 STEP 4: One Pre-Specified Model Variant (Within-Complex Centered Ridge)",
        "protocol": "5 repeats x 5 folds grouped by 30% single-linkage clusters (129 clusters)",
        "models": rows,
        "paired_difference_vs_raw_ridge": boot_diff,
        "paired_difference_vs_global_mean": boot_vs_mean,
        "verdict": verdict
    }
    
    out_json = "results/stage109/STAGE109_CENTERED_RIDGE.json"
    with open(out_json, "w") as f:
        json.dump(out_dict, f, indent=2)
        
    out_csv = "results/stage109/STAGE109_CENTERED_RIDGE_TABLE.csv"
    df_table.to_csv(out_csv, index=False)
    print(f"Saved Step 4 results to {out_json} and {out_csv}")

if __name__ == "__main__":
    main()
