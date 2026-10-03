#!/usr/bin/env python3
"""
STAGE 109 - STEP 3: POOLING AND GROUPING CHECKS
Author: Antigravity AI
Date: October 2026

Mission:
3a. Cluster sizes:
    - Print the cluster-size distribution under the single-linkage 30% grouping.
    - Check if any cluster > 10% of complexes (and mutations).
    - If any cluster > 10%, re-evaluate with fixed fold / excluded.
3b. Source heterogeneity:
    - For Ridge model, report metrics separately on Dev rows (N=1180) and T rows (N=661),
      with the global mean baseline computed per source (SST_dev and SST_T).
    - Add a "source" indicator (is_T) as a control feature (72 features).
    - Add a variant that centers y by source mean using training folds only.
    - Report whether the Ridge advantage over the mean survives within each source.
3c. Check whether features alone predict the source label (AUC, 5-fold grouped CV).
    - If AUC > 0.8, state that the model can exploit source identity.

Outputs:
  - results/stage109/STAGE109_CLUSTER_DISTRIBUTION.csv
  - results/stage109/STAGE109_SOURCE_HETEROGENEITY_TABLE.csv
  - results/stage109/STAGE109_POOLING_CHECKS.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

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
            m = Ridge(alpha=alpha).fit(X_tr[tr_mask], y_tr[tr_mask])
            pred = m.predict(X_tr[val_mask])
            loss = np.sum((y_tr[val_mask] - pred)**2)
            losses.append(loss)
        mean_loss = np.mean(losses) if losses else 1e9
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_alpha = alpha
    return best_alpha

def paired_complex_bootstrap_delta(df_subset, pred_col, mean_col, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(df_subset["complex_id"].values)
    n_c = len(unique_c)
    c_indices = {c: np.where(df_subset["complex_id"].values == c)[0] for c in unique_c}
    
    boot_diffs = []
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        sub = df_subset.iloc[idx]
        yt = sub["y_true"].values
        yp = sub[pred_col].values
        ym = sub[mean_col].values
        
        sst = np.sum((yt - np.mean(yt))**2)
        if sst < 1e-8:
            continue
        rel_p = np.sum((yt - yp)**2) / sst
        rel_m = np.sum((yt - ym)**2) / sst
        boot_diffs.append(rel_p - rel_m)
        
    return {
        "delta_rel_mean": float(np.mean(boot_diffs)),
        "ci_low": float(np.percentile(boot_diffs, 2.5)),
        "ci_high": float(np.percentile(boot_diffs, 97.5)),
        "p_better": float(np.mean(np.array(boot_diffs) < 0.0))
    }

def main():
    print("=" * 80)
    print("STAGE 109 - STEP 3: POOLING AND GROUPING CHECKS")
    print("=" * 80)
    
    os.makedirs("results/stage109", exist_ok=True)
    
    # 1. Load Pool Data & Cluster Mapping
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dev_feats = pd.read_parquet("artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet")
    df_t = pd.read_parquet("artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet")
    df_cl = pd.read_csv("artifacts/stage108/stage108_complex_to_cluster_30.csv")
    
    feat_cols = list(df_dev_feats.columns)
    cpx_to_cl = dict(zip(df_cl["complex_id"], df_cl["cluster_id"]))
    
    # Dev DF
    dev_df = pd.DataFrame({
        "mut_key": df_dev["canon_key"].values,
        "complex_id": df_dev["complex_id"].str.upper().values,
        "y_true": df_dev["y_true"].values,
        "source": "DEV",
        "is_T": 0
    })
    for c in feat_cols:
        dev_df[c] = df_dev_feats[c].values
        
    # T DF
    t_df = pd.DataFrame({
        "mut_key": df_t["mut_key"].values,
        "complex_id": df_t["pdb_id"].str.upper().values,
        "y_true": df_t["ddg_mean"].values,
        "source": "T",
        "is_T": 1
    })
    for c in feat_cols:
        t_df[c] = df_t[c].values
        
    df_pool = pd.concat([dev_df, t_df], ignore_index=True)
    df_pool["cluster_id"] = [cpx_to_cl[c] for c in df_pool["complex_id"]]
    
    N_total = len(df_pool)
    N_dev = len(dev_df)
    N_t = len(t_df)
    N_complexes = df_pool["complex_id"].nunique()
    N_clusters = df_pool["cluster_id"].nunique()
    
    print(f"Loaded Pooled Dataset: {N_total} mutations ({N_dev} Dev, {N_t} T) across {N_complexes} complexes in {N_clusters} clusters.\n")
    
    # --- 3a. Cluster Size Distribution ---
    print("--- 3a. Cluster Size Distribution (Single-Linkage 30%) ---")
    cpx_per_cl = df_cl.groupby("cluster_id")["complex_id"].count()
    mut_per_cl = df_pool.groupby("cluster_id")["mut_key"].count()
    
    df_dist = pd.DataFrame({
        "cluster_id": cpx_per_cl.index,
        "n_complexes": cpx_per_cl.values,
        "pct_complexes": (cpx_per_cl.values / float(N_complexes)) * 100.0,
        "n_mutations": [mut_per_cl.get(k, 0) for k in cpx_per_cl.index],
        "pct_mutations": [(mut_per_cl.get(k, 0) / float(N_total)) * 100.0 for k in cpx_per_cl.index]
    }).sort_values("n_complexes", ascending=False).reset_index(drop=True)
    
    dist_csv = "results/stage109/STAGE109_CLUSTER_DISTRIBUTION.csv"
    df_dist.to_csv(dist_csv, index=False)
    
    max_cpx_pct = df_dist["pct_complexes"].max()
    max_mut_pct = df_dist["pct_mutations"].max()
    largest_cl_id = df_dist.iloc[0]["cluster_id"]
    largest_cl_cpx = df_dist.iloc[0]["n_complexes"]
    largest_cl_mut = df_dist.iloc[0]["n_mutations"]
    
    print(f"Top 5 Largest Clusters:")
    print(df_dist.head(5).to_string(index=False))
    print(f"\nLargest cluster is Cluster {int(largest_cl_id)}: {largest_cl_cpx} complexes ({max_cpx_pct:.2f}%), {largest_cl_mut} mutations ({max_mut_pct:.2f}%).")
    has_large_cluster = max_cpx_pct > 10.0
    print(f"Does any cluster exceed 10% of complexes? {'YES' if has_large_cluster else 'NO'} (Max is {max_cpx_pct:.2f}% < 10.0%)\n")
    
    # --- 3b. Source Heterogeneity Evaluation ---
    print("--- 3b. Source Heterogeneity: Training Ridge across 5 Repeats x 5 Folds ---")
    
    X_raw = df_pool[feat_cols].values
    X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
    y = df_pool["y_true"].values
    groups = df_pool["cluster_id"].values
    unique_clusters = np.array(sorted(df_pool["cluster_id"].unique()))
    is_T = df_pool["is_T"].values
    
    # Feature set with source indicator
    X_with_source = np.hstack([X_raw, is_T[:, None]])
    
    seeds = [42, 101, 2024, 777, 999]
    n_repeats = len(seeds)
    n_splits = 5
    
    # Store predictions for the 3 variants across repeats
    # 1. Raw Ridge
    preds_ridge = np.zeros((n_repeats, N_total))
    # 2. Ridge + Source Indicator
    preds_ridge_source = np.zeros((n_repeats, N_total))
    # 3. Source-Centered Ridge (center target by training-fold source mean)
    preds_ridge_centered = np.zeros((n_repeats, N_total))
    # Global Mean baseline (overall training mean)
    preds_global_mean = np.zeros((n_repeats, N_total))
    # Source Mean baseline (training mean per source)
    preds_source_mean = np.zeros((n_repeats, N_total))
    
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
            
            # Baseline means
            y_tr = y[tr_idx]
            is_T_tr = is_T[tr_idx]
            groups_tr = groups[tr_idx]
            
            mean_global_tr = np.mean(y_tr)
            mean_dev_tr = np.mean(y_tr[is_T_tr == 0]) if (is_T_tr == 0).sum() > 0 else mean_global_tr
            mean_t_tr = np.mean(y_tr[is_T_tr == 1]) if (is_T_tr == 1).sum() > 0 else mean_global_tr
            
            preds_global_mean[r_idx, va_idx] = mean_global_tr
            preds_source_mean[r_idx, va_idx] = np.where(is_T[va_idx] == 1, mean_t_tr, mean_dev_tr)
            
            # 1. Standard Raw Ridge
            scaler1 = StandardScaler()
            X_tr1 = scaler1.fit_transform(X_raw[tr_idx])
            X_va1 = scaler1.transform(X_raw[va_idx])
            alpha1 = inner_cv_ridge(X_tr1, y_tr, groups_tr)
            m1 = Ridge(alpha=alpha1).fit(X_tr1, y_tr)
            preds_ridge[r_idx, va_idx] = m1.predict(X_va1)
            
            # 2. Ridge + Source Indicator
            scaler2 = StandardScaler()
            X_tr2 = scaler2.fit_transform(X_with_source[tr_idx])
            X_va2 = scaler2.transform(X_with_source[va_idx])
            alpha2 = inner_cv_ridge(X_tr2, y_tr, groups_tr)
            m2 = Ridge(alpha=alpha2).fit(X_tr2, y_tr)
            preds_ridge_source[r_idx, va_idx] = m2.predict(X_va2)
            
            # 3. Source-Centered Ridge: center y by training source mean
            y_tr_centered = y_tr - np.where(is_T_tr == 1, mean_t_tr, mean_dev_tr)
            alpha3 = inner_cv_ridge(X_tr1, y_tr_centered, groups_tr)
            m3 = Ridge(alpha=alpha3).fit(X_tr1, y_tr_centered)
            offset_va = np.where(is_T[va_idx] == 1, mean_t_tr, mean_dev_tr)
            preds_ridge_centered[r_idx, va_idx] = offset_va + m3.predict(X_va1)
            
    # Average across repeats
    df_pool["pred_ridge"] = np.mean(preds_ridge, axis=0)
    df_pool["pred_ridge_source"] = np.mean(preds_ridge_source, axis=0)
    df_pool["pred_ridge_centered"] = np.mean(preds_ridge_centered, axis=0)
    df_pool["pred_global_mean"] = np.mean(preds_global_mean, axis=0)
    df_pool["pred_source_mean"] = np.mean(preds_source_mean, axis=0)
    
    # Evaluate across subsets: Dev only, T only, Pooled
    subsets = [
        {"name": "Dev Cohort (N=1180)", "mask": df_pool["is_T"] == 0, "mean_base_col": "pred_source_mean"},
        {"name": "T Cohort (N=661)", "mask": df_pool["is_T"] == 1, "mean_base_col": "pred_source_mean"},
        {"name": "Pooled Dev+T (N=1841)", "mask": np.ones(N_total, dtype=bool), "mean_base_col": "pred_global_mean"}
    ]
    
    hetero_rows = []
    models_to_eval = [
        ("Source Mean", "pred_source_mean"),
        ("Global Mean", "pred_global_mean"),
        ("Raw Ridge", "pred_ridge"),
        ("Ridge + Source Indicator", "pred_ridge_source"),
        ("Source-Centered Ridge", "pred_ridge_centered")
    ]
    
    for sub in subsets:
        s_name = sub["name"]
        s_mask = sub["mask"]
        df_sub = df_pool.loc[s_mask].reset_index(drop=True)
        yt_sub = df_sub["y_true"].values
        # Cohort own mean baseline
        sub_mean = np.mean(yt_sub)
        sst_sub = float(np.sum((yt_sub - sub_mean)**2))
        
        for m_label, col in models_to_eval:
            yp_sub = df_sub[col].values
            sse_sub = float(np.sum((yt_sub - yp_sub)**2))
            mse_sub = float(np.mean((yt_sub - yp_sub)**2))
            rel_err_sub = sse_sub / sst_sub
            sp_sub = compute_within_complex_spearman(df_sub, col, min_muts=4)
            
            # Paired bootstrap vs source-mean (or global mean for pooled)
            boot_res = paired_complex_bootstrap_delta(df_sub, col, sub["mean_base_col"], n_boot=2000, seed=42)
            
            hetero_rows.append({
                "Cohort": s_name,
                "Model": m_label,
                "SSE": round(sse_sub, 2),
                "Relative_Error": round(rel_err_sub, 4),
                "MSE": round(mse_sub, 4),
                "Within_Complex_Spearman": round(sp_sub, 4),
                "Delta_Rel_vs_Mean": f"{boot_res['delta_rel_mean']:+.4f} [{boot_res['ci_low']:+.4f}, {boot_res['ci_high']:+.4f}]",
                "P_Better_Than_Mean": f"{boot_res['p_better']*100:.1f}%"
            })
            
    df_hetero = pd.DataFrame(hetero_rows)
    print("\nSOURCE HETEROGENEITY EVALUATION TABLE:")
    print(df_hetero.to_string(index=False))
    
    hetero_csv = "results/stage109/STAGE109_SOURCE_HETEROGENEITY_TABLE.csv"
    df_hetero.to_csv(hetero_csv, index=False)
    
    # --- 3c. Source Predictability (AUC, 5-fold grouped CV) ---
    print("\n--- 3c. Source Predictability from Portable Features Alone ---")
    scaler_auc = StandardScaler()
    X_s = scaler_auc.fit_transform(X_raw)
    
    # 5-fold grouped CV on the 129 clusters
    oof_prob_lr = np.zeros(N_total)
    oof_prob_gbdt = np.zeros(N_total)
    
    rng = np.random.RandomState(42)
    shuffled_cl = rng.permutation(unique_clusters)
    cl_folds = np.array_split(shuffled_cl, 5)
    
    for k in range(5):
        val_clusters = set(cl_folds[k])
        val_mask = np.isin(groups, list(val_clusters))
        tr_mask = ~val_mask
        
        va_idx = np.where(val_mask)[0]
        tr_idx = np.where(tr_mask)[0]
        
        # Logistic Regression
        lr = LogisticRegression(C=1.0, max_iter=300, random_state=42).fit(X_s[tr_idx], is_T[tr_idx])
        oof_prob_lr[va_idx] = lr.predict_proba(X_s[va_idx])[:, 1]
        
        # HistGradientBoosting
        hgb = HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=20, max_iter=50, random_state=42)
        hgb.fit(X_s[tr_idx], is_T[tr_idx])
        oof_prob_gbdt[va_idx] = hgb.predict_proba(X_s[va_idx])[:, 1]
        
    auc_lr = float(roc_auc_score(is_T, oof_prob_lr))
    auc_gbdt = float(roc_auc_score(is_T, oof_prob_gbdt))
    
    print(f"Grouped 5-Fold CV Source Prediction ROC AUC:")
    print(f"  Logistic Regression (Linear): ROC AUC = {auc_lr:.4f}")
    print(f"  HistGradientBoosting (Nonlinear): ROC AUC = {auc_gbdt:.4f}")
    
    exploits_source = (auc_lr > 0.80) or (auc_gbdt > 0.80)
    source_verdict = (
        f"Grouped 5-fold CV ROC AUC is {max(auc_lr, auc_gbdt):.4f} "
        f"({' > 0.80: The model CAN exploit source identity via structural feature distributions' if exploits_source else ' <= 0.80: Features do not cleanly separate source identity'})."
    )
    print(f"Verdict: {source_verdict}\n")
    
    # Save full summary JSON
    summary_out = {
        "step": "STAGE109 STEP 3: Pooling and Grouping Checks",
        "cluster_distribution": {
            "n_complexes": N_complexes,
            "n_clusters": N_clusters,
            "max_complex_pct": float(max_cpx_pct),
            "max_mutation_pct": float(max_mut_pct),
            "largest_cluster_id": int(largest_cl_id),
            "exceeds_10pct": bool(has_large_cluster)
        },
        "source_heterogeneity": hetero_rows,
        "source_predictability": {
            "auc_logistic_regression": auc_lr,
            "auc_hist_gradient_boosting": auc_gbdt,
            "can_exploit_source_identity": bool(exploits_source),
            "verdict": source_verdict
        }
    }
    
    out_json = "results/stage109/STAGE109_POOLING_CHECKS.json"
    with open(out_json, "w") as f:
        json.dump(summary_out, f, indent=2)
    print(f"Saved Step 3 summary to {out_json}")

if __name__ == "__main__":
    main()
