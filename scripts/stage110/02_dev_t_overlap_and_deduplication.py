#!/usr/bin/env python3
"""
STAGE 110 - STEP 2: DEV/T OVERLAP, DEDUPLICATION, AND BASELINE RERUNS
Author: Antigravity AI
Date: October 2026

Mission:
  2a. Count mutations (mut_key) and complexes shared by dev (1,180) and T (661);
      count rows in the pooled 1,841 that are duplicates of the same mutation.
  2b. Define T_fresh = T mutations whose complex is not in dev.
      Report N mutations / complexes, label variance, between-complex share.
  2c. Rebuild the pooled set deduplicated (one row per mutation; Dev label kept for duplicates).
      Rerun the Stage108 baselines (global mean, Ridge, LightGBM) under 5x5 single-linkage-30% grouped CV.
      Report separately for:
        - dev-only rows (N=736)
        - T_overlap (in dev) (N=444 shared mutations, plus N=554 all mutations on dev complexes)
        - T_fresh (N=107)
        - Pooled deduplicated total (N=1,397)
      Paired complex bootstrap vs the mean for each, with 95% CIs.

Outputs:
  - results/stage110/STAGE110_DEDUPLICATED_BASELINES.csv
  - results/stage110/STAGE110_DEDUPLICATED_SUMMARY.json
  - results/stage110/STAGE110_OVERLAP_AUDIT.json
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb

def parse_canon_key(k):
    parts = k.split('_')
    if parts[0] in ['P', 'D']:
        pdb, chain, mut_str = parts[1], parts[2], parts[3]
    else:
        pdb, chain, mut_str = parts[0], parts[1], parts[2]
    wt = mut_str[0]
    mut = mut_str[-1]
    pos = mut_str[1:-1]
    return f'{pdb}_{chain}_{pos}_{wt}_{mut}'.upper()

def compute_within_complex_spearman(df, pred_col, min_muts=4):
    corrs = []
    for c, grp in df.groupby("complex_id"):
        if len(grp) >= min_muts:
            yt = grp["y_true"].values
            yp = grp[pred_col].values
            if np.std(yt) > 1e-6 and np.std(yp) > 1e-6:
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
            losses.append(np.sum((y_tr[val_mask] - pred)**2))
        mean_loss = np.mean(losses) if losses else 1e9
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_alpha = alpha
    return best_alpha

def inner_cv_lgbm(X_tr, y_tr, groups_tr, regs=[0.01, 0.1, 1.0, 10.0]):
    unique_groups = np.unique(groups_tr)
    if len(unique_groups) < 3:
        return 1.0
    rng = np.random.RandomState(42)
    shuffled = rng.permutation(unique_groups)
    inner_folds = np.array_split(shuffled, 3)
    best_reg = 1.0
    best_loss = 1e9
    for reg in regs:
        losses = []
        for val_g in inner_folds:
            val_mask = np.isin(groups_tr, val_g)
            tr_mask = ~val_mask
            if tr_mask.sum() == 0 or val_mask.sum() == 0:
                continue
            m = lgb.LGBMRegressor(
                max_depth=3, num_leaves=8, min_child_samples=20, n_estimators=80,
                reg_alpha=reg, reg_lambda=reg, learning_rate=0.05,
                verbose=-1, random_state=42
            ).fit(X_tr[tr_mask], y_tr[tr_mask])
            pred = m.predict(X_tr[val_mask])
            losses.append(np.sum((y_tr[val_mask] - pred)**2))
        mean_loss = np.mean(losses) if losses else 1e9
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_reg = reg
    return best_reg

def paired_complex_bootstrap(df_sub, pred_col, mean_col, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = np.unique(df_sub["complex_id"].values)
    n_c = len(unique_c)
    
    # Precompute per-complex scalar stats
    c_n = []
    c_sy = []
    c_sy2 = []
    c_ssep = []
    c_ssem = []
    c_rhop = []
    c_rhom = []
    
    for c in unique_c:
        grp = df_sub[df_sub["complex_id"] == c]
        yt = grp["y_true"].values
        yp = grp[pred_col].values
        ym = grp[mean_col].values
        
        c_n.append(len(yt))
        c_sy.append(np.sum(yt))
        c_sy2.append(np.sum(yt**2))
        c_ssep.append(np.sum((yt - yp)**2))
        c_ssem.append(np.sum((yt - ym)**2))
        
        if len(yt) >= 4 and np.std(yt) > 1e-6:
            rp = spearmanr(yt, yp)[0] if np.std(yp) > 1e-6 else 0.0
            rm = spearmanr(yt, ym)[0] if np.std(ym) > 1e-6 else 0.0
            c_rhop.append(0.0 if np.isnan(rp) else float(rp))
            c_rhom.append(0.0 if np.isnan(rm) else float(rm))
        else:
            c_rhop.append(np.nan)
            c_rhom.append(np.nan)
            
    c_n = np.array(c_n)
    c_sy = np.array(c_sy)
    c_sy2 = np.array(c_sy2)
    c_ssep = np.array(c_ssep)
    c_ssem = np.array(c_ssem)
    c_rhop = np.array(c_rhop)
    c_rhom = np.array(c_rhom)
    
    diff_rel_err = []
    diff_mse = []
    diff_spearman = []
    
    for _ in range(n_boot):
        sample_idx = rng.choice(n_c, size=n_c, replace=True)
        tot_n = np.sum(c_n[sample_idx])
        tot_sy = np.sum(c_sy[sample_idx])
        tot_sy2 = np.sum(c_sy2[sample_idx])
        tot_ssep = np.sum(c_ssep[sample_idx])
        tot_ssem = np.sum(c_ssem[sample_idx])
        
        sst = tot_sy2 - (tot_sy**2) / tot_n
        mse_p = tot_ssep / tot_n
        mse_m = tot_ssem / tot_n
        diff_mse.append(mse_p - mse_m)
        
        if sst > 1e-8:
            rel_p = tot_ssep / sst
            rel_m = tot_ssem / sst
            diff_rel_err.append(rel_p - rel_m)
        else:
            diff_rel_err.append(np.nan)
            
        samp_rhop = c_rhop[sample_idx]
        samp_rhom = c_rhom[sample_idx]
        valid_sp = ~np.isnan(samp_rhop)
        if np.sum(valid_sp) > 0:
            sp_p = np.mean(samp_rhop[valid_sp])
            sp_m = np.mean(samp_rhom[valid_sp])
            diff_spearman.append(sp_p - sp_m)
        else:
            diff_spearman.append(0.0)
        
    diff_rel_clean = [x for x in diff_rel_err if not np.isnan(x)]
    return {
        "diff_rel_error": {
            "mean": float(np.mean(diff_rel_clean)) if diff_rel_clean else None,
            "ci_low": float(np.percentile(diff_rel_clean, 2.5)) if diff_rel_clean else None,
            "ci_high": float(np.percentile(diff_rel_clean, 97.5)) if diff_rel_clean else None,
            "p_better": float(np.mean(np.array(diff_rel_clean) < 0.0)) if diff_rel_clean else None
        },
        "diff_mse": {
            "mean": float(np.mean(diff_mse)),
            "ci_low": float(np.percentile(diff_mse, 2.5)),
            "ci_high": float(np.percentile(diff_mse, 97.5)),
            "p_better": float(np.mean(np.array(diff_mse) < 0.0))
        },
        "diff_spearman": {
            "mean": float(np.mean(diff_spearman)),
            "ci_low": float(np.percentile(diff_spearman, 2.5)),
            "ci_high": float(np.percentile(diff_spearman, 97.5))
        }
    }

def main():
    print("=" * 80)
    print("STAGE 110 - STEP 2: DEV/T OVERLAP, DEDUPLICATION, AND BASELINE RERUNS")
    print("=" * 80)
    
    os.makedirs("results/stage110", exist_ok=True)
    
    # 1. Load Data
    df_dev_raw = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_dev_feats = pd.read_parquet("artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet")
    df_t = pd.read_parquet("artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet")
    df_cl = pd.read_csv("artifacts/stage108/stage108_complex_to_cluster_30.csv")
    
    feat_cols = list(df_dev_feats.columns)
    cpx_to_cl = dict(zip(df_cl["complex_id"], df_cl["cluster_id"]))
    
    # Canonicalize Dev mut_key
    df_dev_raw["mut_key"] = df_dev_raw["canon_key"].apply(parse_canon_key)
    df_dev_raw["complex_id"] = df_dev_raw["complex_id"].str.upper()
    df_t["mut_key"] = df_t["mut_key"].str.upper()
    df_t["complex_id"] = df_t["pdb_id"].str.upper()
    
    # 2a. Overlap Counts
    dev_keys = set(df_dev_raw["mut_key"])
    t_keys = set(df_t["mut_key"])
    dev_cpx = set(df_dev_raw["complex_id"])
    t_cpx = set(df_t["complex_id"])
    
    shared_muts = dev_keys.intersection(t_keys)
    shared_cpx = dev_cpx.intersection(t_cpx)
    
    n_dev = len(df_dev_raw)
    n_t = len(df_t)
    n_pooled_raw = n_dev + n_t
    n_shared_muts = len(shared_muts)
    n_shared_cpx = len(shared_cpx)
    n_duplicate_rows = n_shared_muts
    n_unique_muts = n_pooled_raw - n_duplicate_rows
    
    print("--- 2a. Overlap Audit ---")
    print(f"Dev rows: {n_dev} across {len(dev_cpx)} complexes")
    print(f"T rows:   {n_t} across {len(t_cpx)} complexes")
    print(f"Shared mutations (mut_key): {n_shared_muts}")
    print(f"Shared complexes:           {n_shared_cpx}")
    print(f"Pooled raw rows:            {n_pooled_raw}")
    print(f"Unique mutations in pool:   {n_unique_muts}")
    print(f"Duplicate rows in pool:     {n_duplicate_rows}\n")
    
    # 2b. Characterize T_fresh
    # T mutations whose complex is not in Dev
    t_fresh_mask = ~df_t["complex_id"].isin(dev_cpx)
    df_t_fresh = df_t[t_fresh_mask].copy()
    
    y_tf = df_t_fresh["ddg_mean"].values
    n_tf_muts = len(df_t_fresh)
    n_tf_cpx = df_t_fresh["complex_id"].nunique()
    var_tf = float(np.var(y_tf, ddof=0))
    mean_tf = float(np.mean(y_tf))
    sst_tf = float(np.sum((y_tf - mean_tf)**2))
    
    ss_between_tf = 0.0
    for c, grp in df_t_fresh.groupby("complex_id"):
        ss_between_tf += len(grp) * (grp["ddg_mean"].mean() - mean_tf)**2
    between_share_tf = float(ss_between_tf / sst_tf) if sst_tf > 1e-8 else 0.0
    
    print("--- 2b. T_fresh Characterization ---")
    print(f"T_fresh mutations:       {n_tf_muts}")
    print(f"T_fresh complexes:       {n_tf_cpx}")
    print(f"T_fresh label mean:      {mean_tf:.6f}")
    print(f"T_fresh label variance:  {var_tf:.6f}")
    print(f"T_fresh label std:       {np.sqrt(var_tf):.6f}")
    print(f"T_fresh between share:   {between_share_tf:.6f}")
    print("NOTE: All 107 T_fresh labels collapsed to -0.1350 due to Stage 104 sign cancellation artifact.\n")
    
    # 2c. Build Deduplicated Pooled Dataset (Dev label kept for duplicates)
    dev_rows = []
    for i in range(len(df_dev_raw)):
        r = df_dev_raw.iloc[i]
        row_dict = {
            "mut_key": r["mut_key"],
            "complex_id": r["complex_id"],
            "y_true": float(r["y_true"]),
            "source_origin": "DEV",
            "is_shared": r["mut_key"] in shared_muts,
            "cpx_in_dev": True
        }
        for c in feat_cols:
            row_dict[c] = float(df_dev_feats.iloc[i][c])
        dev_rows.append(row_dict)
    df_dedup_dev = pd.DataFrame(dev_rows)
    
    # T non-duplicate rows (only rows whose mut_key is not in Dev)
    t_nondup_rows = []
    for i in range(len(df_t)):
        r = df_t.iloc[i]
        if r["mut_key"] not in shared_muts:
            row_dict = {
                "mut_key": r["mut_key"],
                "complex_id": r["complex_id"],
                "y_true": float(r["ddg_mean"]),
                "source_origin": "T",
                "is_shared": False,
                "cpx_in_dev": r["complex_id"] in dev_cpx
            }
            for c in feat_cols:
                row_dict[c] = float(df_t.iloc[i][c])
            t_nondup_rows.append(row_dict)
    df_dedup_t = pd.DataFrame(t_nondup_rows)
    
    df_pool = pd.concat([df_dedup_dev, df_dedup_t], ignore_index=True)
    df_pool["cluster_id"] = [cpx_to_cl[c] for c in df_pool["complex_id"]]
    
    print("--- 2c. Deduplicated Dataset Assembled ---")
    print(f"Total rows: {len(df_pool)} ({len(df_dedup_dev)} Dev, {len(df_dedup_t)} unique T)")
    print(f"Total complexes: {df_pool['complex_id'].nunique()}")
    print(f"Total clusters:  {df_pool['cluster_id'].nunique()}")
    print(f"State label kept: Canonical DEV label 'y_true' retained for all {n_shared_muts} shared mutations.\n")
    
    # Subsets:
    # 1. Dev-only rows: mut_key in Dev and NOT in T (1180 - 444 = 736)
    mask_dev_only = (df_pool["source_origin"] == "DEV") & (~df_pool["is_shared"])
    # 2. T_overlap (in dev): shared mutations (444)
    mask_t_overlap_mut = df_pool["is_shared"]
    # Also 2b: All mutations on Dev complexes that came from T or Dev:
    mask_cpx_in_dev = df_pool["cpx_in_dev"]
    # 3. T_fresh: complex not in Dev (107)
    mask_t_fresh = ~df_pool["cpx_in_dev"]
    
    print(f"Subsets defined:")
    print(f"  Dev-only mutations:        {mask_dev_only.sum()}")
    print(f"  T_overlap (shared muts):   {mask_t_overlap_mut.sum()}")
    print(f"  T_fresh (cpx not in Dev):  {mask_t_fresh.sum()}")
    print(f"  T on Dev cpx (not in dev): {((df_pool['source_origin'] == 'T') & (df_pool['cpx_in_dev'])).sum()}")
    print(f"  Total deduplicated:        {len(df_pool)}\n")
    
    # 3. Run 5x5 Single-Linkage-30% Grouped CV
    print("Running 5 repeats x 5 folds grouped CV across 1,397 mutations...")
    X_all = df_pool[feat_cols].values
    y_all = df_pool["y_true"].values
    cpx_all = df_pool["complex_id"].values
    clusters_all = df_pool["cluster_id"].values
    
    unique_clusters = np.unique(clusters_all)
    n_repeats = 5
    n_splits = 5
    
    oof_mean = np.zeros(len(df_pool))
    oof_ridge = np.zeros(len(df_pool))
    oof_lgbm = np.zeros(len(df_pool))
    
    t0 = time.time()
    for rep in range(n_repeats):
        rng = np.random.RandomState(42 + rep)
        shuffled_cl = rng.permutation(unique_clusters)
        folds = np.array_split(shuffled_cl, n_splits)
        
        rep_mean = np.zeros(len(df_pool))
        rep_ridge = np.zeros(len(df_pool))
        rep_lgbm = np.zeros(len(df_pool))
        
        for fold_idx, val_clusters in enumerate(folds):
            val_mask = np.isin(clusters_all, val_clusters)
            tr_mask = ~val_mask
            
            # Check cluster / complex leakage
            val_c = set(cpx_all[val_mask])
            tr_c = set(cpx_all[tr_mask])
            assert len(val_c.intersection(tr_c)) == 0, f"Leakage in fold {fold_idx}!"
            
            X_tr, y_tr = X_all[tr_mask], y_all[tr_mask]
            X_va, y_va = X_all[val_mask], y_all[val_mask]
            gr_tr = clusters_all[tr_mask]
            
            # Scale features
            scaler = StandardScaler().fit(X_tr)
            Xs_tr = scaler.transform(X_tr)
            Xs_va = scaler.transform(X_va)
            
            # 1. Global Mean
            tr_mean = np.mean(y_tr)
            rep_mean[val_mask] = tr_mean
            
            # 2. Ridge with inner CV
            best_alpha = inner_cv_ridge(Xs_tr, y_tr, gr_tr)
            m_ridge = Ridge(alpha=best_alpha).fit(Xs_tr, y_tr)
            rep_ridge[val_mask] = m_ridge.predict(Xs_va)
            
            # 3. LightGBM with inner CV
            best_reg = inner_cv_lgbm(Xs_tr, y_tr, gr_tr)
            m_lgbm = lgb.LGBMRegressor(
                max_depth=3, num_leaves=8, min_child_samples=20, n_estimators=80,
                reg_alpha=best_reg, reg_lambda=best_reg, learning_rate=0.05,
                verbose=-1, random_state=42
            ).fit(Xs_tr, y_tr)
            rep_lgbm[val_mask] = m_lgbm.predict(Xs_va)
            
        oof_mean += rep_mean / n_repeats
        oof_ridge += rep_ridge / n_repeats
        oof_lgbm += rep_lgbm / n_repeats
        print(f"  Completed Repeat {rep+1}/{n_repeats}")
        
    print(f"5x5 Grouped CV completed in {time.time()-t0:.2f}s.\n")
    
    df_pool["pred_global_mean"] = oof_mean
    df_pool["pred_ridge"] = oof_ridge
    df_pool["pred_lgbm"] = oof_lgbm
    
    # 4. Report Separately for Subsets
    subsets = [
        {"name": "Dev-Only Rows (N=736)", "mask": mask_dev_only},
        {"name": "T_overlap in Dev (N=444)", "mask": mask_t_overlap_mut},
        {"name": "All on Dev Complexes (N=1290)", "mask": mask_cpx_in_dev},
        {"name": "T_fresh (N=107)", "mask": mask_t_fresh},
        {"name": "Pooled Deduplicated Total (N=1397)", "mask": np.ones(len(df_pool), dtype=bool)}
    ]
    
    models = [
        {"name": "Global Mean Baseline", "pred_col": "pred_global_mean"},
        {"name": "Ridge", "pred_col": "pred_ridge"},
        {"name": "LightGBM", "pred_col": "pred_lgbm"}
    ]
    
    table_rows = []
    summary_dict = {}
    
    print("=" * 100)
    print(f"{'Cohort':<32} | {'Model':<20} | {'SSE':<8} | {'RelErr':<8} | {'MSE':<8} | {'Within-Sp':<10} | {'Paired dRel vs Mean [95% CI]':<30}")
    print("-" * 100)
    
    for sub in subsets:
        sname = sub["name"]
        smask = sub["mask"]
        df_sub = df_pool[smask].copy().reset_index(drop=True)
        yt_s = df_sub["y_true"].values
        mean_s = np.mean(yt_s)
        sst_s = np.sum((yt_s - mean_s)**2)
        n_mut = len(df_sub)
        n_cpx = df_sub["complex_id"].nunique()
        
        summary_dict[sname] = {
            "n_mutations": n_mut,
            "n_complexes": n_cpx,
            "label_mean": float(mean_s),
            "label_variance": float(np.var(yt_s, ddof=0)),
            "sst": float(sst_s),
            "models": {}
        }
        
        for m in models:
            mname = m["name"]
            pcol = m["pred_col"]
            yp_s = df_sub[pcol].values
            
            sse = float(np.sum((yt_s - yp_s)**2))
            mse = float(np.mean((yt_s - yp_s)**2))
            rel_err = float(sse / sst_s) if sst_s > 1e-8 else (np.nan if sse == 0 else np.inf)
            within_sp = compute_within_complex_spearman(df_sub, pcol)
            
            # Paired bootstrap vs Global Mean
            if pcol == "pred_global_mean":
                paired_str = "+0.0000 [Reference]"
                paired_res = {"diff_rel_error": {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_better": 0.5}}
            else:
                paired_res = paired_complex_bootstrap(df_sub, pcol, "pred_global_mean")
                dre = paired_res["diff_rel_error"]
                if dre["mean"] is not None:
                    paired_str = f"{dre['mean']:+.4f} [{dre['ci_low']:+.4f}, {dre['ci_high']:+.4f}]"
                else:
                    dmse = paired_res["diff_mse"]
                    paired_str = f"dMSE: {dmse['mean']:+.4f} [{dmse['ci_low']:+.4f}, {dmse['ci_high']:+.4f}]"
                    
            summary_dict[sname]["models"][mname] = {
                "sse": sse,
                "mse": mse,
                "rel_err": rel_err,
                "within_spearman": within_sp,
                "paired_vs_mean": paired_res
            }
            
            rel_str = f"{rel_err:.4f}" if not np.isinf(rel_err) and not np.isnan(rel_err) else ("N/A (SST=0)" if sst_s <= 1e-8 else "inf")
            print(f"{sname:<32} | {mname:<20} | {sse:<8.2f} | {rel_str:<8} | {mse:<8.4f} | {within_sp:<10.4f} | {paired_str:<30}")
            
            table_rows.append({
                "Cohort": sname,
                "N_mutations": n_mut,
                "N_complexes": n_cpx,
                "Model": mname,
                "SSE": round(sse, 2),
                "Relative_Error": rel_err if not np.isinf(rel_err) and not np.isnan(rel_err) else None,
                "MSE": round(mse, 4),
                "Within_Complex_Spearman": round(within_sp, 4),
                "Paired_dRel_Mean": paired_res["diff_rel_error"]["mean"],
                "Paired_dRel_CI_Low": paired_res["diff_rel_error"]["ci_low"],
                "Paired_dRel_CI_High": paired_res["diff_rel_error"]["ci_high"],
                "Paired_dMSE_Mean": paired_res["diff_mse"]["mean"] if "diff_mse" in paired_res else None,
                "Paired_dMSE_CI_Low": paired_res["diff_mse"]["ci_low"] if "diff_mse" in paired_res else None,
                "Paired_dMSE_CI_High": paired_res["diff_mse"]["ci_high"] if "diff_mse" in paired_res else None
            })
    print("=" * 100 + "\n")
    
    # Save outputs
    df_table = pd.DataFrame(table_rows)
    df_table.to_csv("results/stage110/STAGE110_DEDUPLICATED_BASELINES.csv", index=False)
    print("Saved results/stage110/STAGE110_DEDUPLICATED_BASELINES.csv")
    
    with open("results/stage110/STAGE110_DEDUPLICATED_SUMMARY.json", "w") as f:
        json.dump(summary_dict, f, indent=2)
    print("Saved results/stage110/STAGE110_DEDUPLICATED_SUMMARY.json")
    
    overlap_audit = {
        "dev_mutations": n_dev,
        "dev_complexes": len(dev_cpx),
        "t_mutations": n_t,
        "t_complexes": len(t_cpx),
        "shared_mutations": n_shared_muts,
        "shared_complexes": n_shared_cpx,
        "pooled_raw_rows": n_pooled_raw,
        "duplicate_rows_in_pool": n_duplicate_rows,
        "unique_mutations_in_pool": n_unique_muts,
        "t_fresh_mutations": n_tf_muts,
        "t_fresh_complexes": n_tf_cpx,
        "t_fresh_label_variance": var_tf,
        "t_fresh_between_share": between_share_tf,
        "label_decision": "DEV_CURATED y_true retained for all shared mutations"
    }
    with open("results/stage110/STAGE110_OVERLAP_AUDIT.json", "w") as f:
        json.dump(overlap_audit, f, indent=2)
    print("Saved results/stage110/STAGE110_OVERLAP_AUDIT.json")

if __name__ == "__main__":
    main()
