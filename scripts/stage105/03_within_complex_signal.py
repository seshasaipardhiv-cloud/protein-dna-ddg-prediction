#!/usr/bin/env python3
"""
STAGE 105 - STEP 3: WITHIN-COMPLEX SIGNAL & BETWEEN-COMPLEX OFFSET ON TRAINING POOL T
Author: Antigravity AI
Date: October 2026

Mission:
Evaluate whether biophysical features carry usable within-complex ranking signal on
strictly non-homologous data (Training Pool T, N=661 mutations, 126 complexes, 88 cluster_30 groups):
  a. Using portable operator features on T with cluster_30 GroupKFold (repeated across 5 seeds):
     center both y and predictions within each complex (subtract complex mean) and report
     within-complex R² and mean per-complex Spearman (complexes with >= 4 mutations only),
     with complex-level bootstrap 95% CIs.
  b. Compare to:
     - Simple physico-chemical features (6 basic deltas: vol, charge, donors, acceptors, hbond, hydropathy)
     - Random-permutation control (labels shuffled within each complex)
  c. Separately test whether ANY feature predicts complex-level mean ddG across clusters
     (complex-level regression, cluster_30 grouped, leave-cluster-out cross-validation).
     Report R² and CI.

Outputs:
  - results/stage105/STAGE105_WITHIN_COMPLEX_SIGNAL_T.csv
  - results/stage105/STAGE105_BETWEEN_COMPLEX_SIGNAL_T.csv
  - results/stage105/STAGE105_STEP3_SUMMARY.json
"""

import os
import json
import time
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from scipy.stats import spearmanr, pearsonr

def fit_predict_portable_stage98(X_t_tr, X_c_tr, y_tr, X_t_va, X_c_va, trans_alpha=100.0, ctx_alpha=200.0):
    # Symmetrized training
    X_t_sym = np.vstack([X_t_tr, -X_t_tr])
    y_sym = np.concatenate([y_tr, -y_tr])
    X_c_sym = np.vstack([X_c_tr, X_c_tr])
    
    scaler_t = StandardScaler().fit(X_t_sym)
    Xs_t_tr = scaler_t.transform(X_t_sym)
    Xs_t_va_pos = scaler_t.transform(X_t_va)
    Xs_t_va_neg = scaler_t.transform(-X_t_va)
    
    scaler_c = StandardScaler().fit(X_c_sym)
    Xs_c_tr = scaler_c.transform(X_c_sym)
    Xs_c_va = scaler_c.transform(X_c_va)
    
    # Transition tower: Ridge odd projection
    reg_t = Ridge(alpha=trans_alpha, fit_intercept=False).fit(Xs_t_tr, y_sym)
    f_val = 0.5 * (reg_t.predict(Xs_t_va_pos) - reg_t.predict(Xs_t_va_neg))
    
    # Context tower: gating multiplier
    reg_c = Ridge(alpha=ctx_alpha, fit_intercept=True).fit(Xs_c_tr, np.abs(y_sym))
    p_c_va = reg_c.predict(Xs_c_va)
    mean_c = np.mean(reg_c.predict(Xs_c_tr))
    std_c = np.std(p_c_va) if np.std(p_c_va) > 1e-6 else 1.0
    gate = np.clip(1.0 + 0.15 * (p_c_va - mean_c) / std_c, 0.7, 1.4)
    
    return f_val * gate

def fit_predict_simple(X_tr, y_tr, X_va, alpha=100.0):
    X_sym = np.vstack([X_tr, -X_tr])
    y_sym = np.concatenate([y_tr, -y_tr])
    scaler = StandardScaler().fit(X_sym)
    Xs_tr = scaler.transform(X_sym)
    Xs_va_pos = scaler.transform(X_va)
    Xs_va_neg = scaler.transform(-X_va)
    reg = Ridge(alpha=alpha, fit_intercept=False).fit(Xs_tr, y_sym)
    return 0.5 * (reg.predict(Xs_va_pos) - reg.predict(Xs_va_neg))

def compute_complex_bootstrap_metrics(y_true, y_pred, complexes, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = [c for c in np.unique(complexes) if np.sum(complexes == c) >= 4]
    n_c = len(unique_c)
    
    # Per-complex spearmans
    c_spearmans = {}
    for c in unique_c:
        m = complexes == c
        yt_c = y_true[m]
        yp_c = y_pred[m]
        if np.std(yt_c) > 1e-8 and np.std(yp_c) > 1e-8:
            sr = spearmanr(yt_c, yp_c)[0]
            c_spearmans[c] = sr if not np.isnan(sr) else 0.0
        else:
            c_spearmans[c] = 0.0
            
    # Centered y and y_pred for complexes with >= 4 muts
    c_indices = {c: np.where(complexes == c)[0] for c in unique_c}
    
    boot_spearmans = []
    boot_r2_withins = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        boot_spearmans.append(np.mean([c_spearmans[c] for c in sample_c]))
        
        # Within-complex R2
        idx = np.concatenate([c_indices[c] for c in sample_c])
        yt = y_true[idx]
        yp = y_pred[idx]
        cx = complexes[idx]
        
        # Center within complex for this bootstrap sample
        yt_cent = np.zeros_like(yt)
        yp_cent = np.zeros_like(yp)
        for c in np.unique(cx):
            m = cx == c
            yt_cent[m] = yt[m] - np.mean(yt[m])
            yp_cent[m] = yp[m] - np.mean(yp[m])
            
        ssw = np.sum(yt_cent**2)
        sse_w = np.sum((yt_cent - yp_cent)**2)
        r2_w = 1.0 - (sse_w / ssw) if ssw > 1e-8 else 0.0
        boot_r2_withins.append(r2_w)
        
    return {
        "mean_spearman": float(np.mean(list(c_spearmans.values()))),
        "median_spearman": float(np.median(list(c_spearmans.values()))),
        "spearman_ci_low": float(np.percentile(boot_spearmans, 2.5)),
        "spearman_ci_high": float(np.percentile(boot_spearmans, 97.5)),
        "r2_within_ci_low": float(np.percentile(boot_r2_withins, 2.5)),
        "r2_within_ci_high": float(np.percentile(boot_r2_withins, 97.5))
    }

def main():
    print("=" * 80)
    print("STAGE 105 - STEP 3: WITHIN-COMPLEX SIGNAL ON TRAINING POOL T")
    print("=" * 80)
    
    # 1. Load T features
    t_path = "artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet"
    assert os.path.exists(t_path), f"Missing {t_path}"
    df_t = pd.read_parquet(t_path)
    
    y = df_t['ddg_mean'].values
    complexes = df_t['pdb_id'].values
    clusters = df_t['cluster_30'].values
    unique_clusters = np.array(sorted(df_t['cluster_30'].unique()))
    
    print(f"Loaded Training Pool T: N={len(df_t)} mutations across {df_t['pdb_id'].nunique()} complexes in {len(unique_clusters)} cluster_30 groups.")
    
    # Feature columns
    trans_cols = [c for c in df_t.columns if c.startswith('trans_delta_') or c.startswith('inter_')]
    ctx_cols = [c for c in df_t.columns if c.startswith('ctx_')]
    simple_cols = ['trans_delta_volume', 'trans_delta_charge', 'trans_delta_donors', 'trans_delta_acceptors', 'trans_delta_hbond_capacity', 'trans_delta_hydropathy']
    
    X_trans = df_t[trans_cols].values
    X_ctx = df_t[ctx_cols].values
    X_simple = df_t[simple_cols].values
    
    # 2. 5-Seed Repeated 5-Fold GroupKFold by cluster_30
    seeds = [42, 101, 2024, 777, 999]
    print(f"\nEvaluating across {len(seeds)} random seeds with 5-fold cluster_30 GroupKFold...")
    
    model_preds = {
        "Portable Stage 98": np.zeros((len(seeds), len(df_t))),
        "Simple Physico-Chem": np.zeros((len(seeds), len(df_t)))
    }
    
    for s_idx, seed in enumerate(seeds):
        rng = np.random.RandomState(seed)
        shuffled_cl = rng.permutation(unique_clusters)
        folds = np.array_split(shuffled_cl, 5)
        
        for k in range(5):
            val_cl = set(folds[k])
            val_mask = df_t['cluster_30'].isin(val_cl).values
            tr_mask = ~val_mask
            
            # Portable Stage 98
            pred_s98 = fit_predict_portable_stage98(
                X_trans[tr_mask], X_ctx[tr_mask], y[tr_mask],
                X_trans[val_mask], X_ctx[val_mask]
            )
            model_preds["Portable Stage 98"][s_idx, val_mask] = pred_s98
            
            # Simple Physico-Chem
            pred_simp = fit_predict_simple(
                X_simple[tr_mask], y[tr_mask],
                X_simple[val_mask]
            )
            model_preds["Simple Physico-Chem"][s_idx, val_mask] = pred_simp

    # 3. Random-Permutation Control (1,000 iterations)
    print("\nRunning Random-Permutation Control (labels shuffled within each complex, 1,000 permutations)...")
    rng_perm = np.random.RandomState(42)
    unique_c_ge4 = [c for c in np.unique(complexes) if np.sum(complexes == c) >= 4]
    
    perm_spearmans = []
    perm_r2_withins = []
    
    mask_ge4 = np.array([np.sum(complexes == c) >= 4 for c in complexes])
    y_ge4 = y[mask_ge4]
    c_ge4 = complexes[mask_ge4]
    
    # Calculate SSW for complexes with >= 4 muts
    y_cent_ge4 = np.zeros_like(y_ge4)
    for c in np.unique(c_ge4):
        m = c_ge4 == c
        y_cent_ge4[m] = y_ge4[m] - np.mean(y_ge4[m])
    ssw_ge4 = np.sum(y_cent_ge4**2)
    
    for _ in range(1000):
        y_shuff = np.zeros_like(y)
        for c in np.unique(complexes):
            m = complexes == c
            y_shuff[m] = rng_perm.permutation(y[m])
            
        # Spearman on shuffled
        sp_list = []
        for c in unique_c_ge4:
            m = complexes == c
            if np.std(y[m]) > 1e-8 and np.std(y_shuff[m]) > 1e-8:
                sr = spearmanr(y[m], y_shuff[m])[0]
                if not np.isnan(sr):
                    sp_list.append(sr)
        perm_spearmans.append(np.mean(sp_list))
        
        # R2 within for shuffled
        y_shuff_ge4 = y_shuff[mask_ge4]
        ys_cent = np.zeros_like(y_shuff_ge4)
        for c in np.unique(c_ge4):
            m = c_ge4 == c
            ys_cent[m] = y_shuff_ge4[m] - np.mean(y_shuff_ge4[m])
        sse_shuff = np.sum((y_cent_ge4 - ys_cent)**2)
        perm_r2_withins.append(1.0 - (sse_shuff / ssw_ge4))
        
    print(f"Permutation Control Mean Spearman: {np.mean(perm_spearmans):.4f} [95% null range: {np.percentile(perm_spearmans, 2.5):.4f}, {np.percentile(perm_spearmans, 97.5):.4f}]")
    print(f"Permutation Control Within R2:     {np.mean(perm_r2_withins):.4f} [95% null range: {np.percentile(perm_r2_withins, 2.5):.4f}, {np.percentile(perm_r2_withins, 97.5):.4f}]")
    
    # 4. Compute within-complex metrics for all models
    print("\n" + "=" * 80)
    print("STEP 3a & 3b: WITHIN-COMPLEX EVALUATION TABLE (COMPLEXES WITH >= 4 MUTATIONS)")
    print("=" * 80)
    
    within_records = []
    
    for m_name in ["Portable Stage 98", "Simple Physico-Chem"]:
        # Average prediction across seeds
        y_pred_avg = np.mean(model_preds[m_name], axis=0)
        
        # Center within complex
        y_cent = np.zeros_like(y)
        yp_cent = np.zeros_like(y_pred_avg)
        for c in np.unique(complexes):
            m = complexes == c
            y_cent[m] = y[m] - np.mean(y[m])
            yp_cent[m] = y_pred_avg[m] - np.mean(y_pred_avg[m])
            
        sse_w = np.sum((y_cent[mask_ge4] - yp_cent[mask_ge4])**2)
        r2_w = 1.0 - (sse_w / ssw_ge4)
        
        # Centered Pearson r
        pr_w = pearsonr(y_cent[mask_ge4], yp_cent[mask_ge4])[0]
        
        # Bootstrap CIs
        boot_ci = compute_complex_bootstrap_metrics(y, y_pred_avg, complexes, n_boot=2000, seed=42)
        
        within_records.append({
            "Model": m_name,
            "N_complexes_ge4": len(unique_c_ge4),
            "N_mutations_ge4": int(np.sum(mask_ge4)),
            "Within_Complex_R2": round(r2_w, 4),
            "Within_R2_95CI": f"[{boot_ci['r2_within_ci_low']:.4f}, {boot_ci['r2_within_ci_high']:.4f}]",
            "Centered_Pearson_r": round(pr_w, 4),
            "Mean_Per_Complex_Spearman": round(boot_ci['mean_spearman'], 4),
            "Median_Per_Complex_Spearman": round(boot_ci['median_spearman'], 4),
            "Spearman_95CI": f"[{boot_ci['spearman_ci_low']:.4f}, {boot_ci['spearman_ci_high']:.4f}]",
            "CI_Excludes_Zero": bool(boot_ci['spearman_ci_low'] > 0.0)
        })
        
    # Add permutation control row
    within_records.append({
        "Model": "Random-Permutation Control (Null)",
        "N_complexes_ge4": len(unique_c_ge4),
        "N_mutations_ge4": int(np.sum(mask_ge4)),
        "Within_Complex_R2": round(float(np.mean(perm_r2_withins)), 4),
        "Within_R2_95CI": f"[{float(np.percentile(perm_r2_withins, 2.5)):.4f}, {float(np.percentile(perm_r2_withins, 97.5)):.4f}]",
        "Centered_Pearson_r": 0.0,
        "Mean_Per_Complex_Spearman": round(float(np.mean(perm_spearmans)), 4),
        "Median_Per_Complex_Spearman": round(float(np.median(perm_spearmans)), 4),
        "Spearman_95CI": f"[{float(np.percentile(perm_spearmans, 2.5)):.4f}, {float(np.percentile(perm_spearmans, 97.5)):.4f}]",
        "CI_Excludes_Zero": False
    })
    
    df_within = pd.DataFrame(within_records)
    print(df_within.to_string(index=False))
    df_within.to_csv("results/stage105/STAGE105_WITHIN_COMPLEX_SIGNAL_T.csv", index=False)
    
    # 5. Complex-Level Offset Prediction (Between-Complex Signal)
    print("\n" + "=" * 80)
    print("STEP 3c: COMPLEX-LEVEL MEAN ddG PREDICTION (BETWEEN-COMPLEX SIGNAL)")
    print("=" * 80)
    
    # Aggregate features and true ddG to complex level
    c_df = df_t.groupby('pdb_id').agg({
        'ddg_mean': 'mean',
        'cluster_30': 'first',
        **{c: 'mean' for c in df_t.columns if c.startswith('ctx_') or c.startswith('trans_delta_') or c.startswith('inter_')}
    }).reset_index()
    
    y_c = c_df['ddg_mean'].values
    clusters_c = c_df['cluster_30'].values
    sst_c = float(np.sum((y_c - np.mean(y_c))**2))
    
    logo = LeaveOneGroupOut()
    
    # Test all individual features
    all_candidate_feats = [c for c in c_df.columns if c.startswith('ctx_') or c.startswith('trans_delta_')]
    feat_results = []
    
    for f in all_candidate_feats:
        X_f = c_df[[f]].values
        y_pred_f = np.zeros(len(c_df))
        for tr, val in logo.split(X_f, y_c, groups=clusters_c):
            lr = Ridge(alpha=10.0).fit(X_f[tr], y_c[tr])
            y_pred_f[val] = lr.predict(X_f[val])
        sse_f = float(np.sum((y_c - y_pred_f)**2))
        r2_f = 1.0 - (sse_f / sst_c)
        pr_f = float(pearsonr(y_c, y_pred_f)[0]) if np.std(y_pred_f) > 1e-8 else 0.0
        feat_results.append({
            "feature": f,
            "R2": r2_f,
            "pearson_r": pr_f
        })
        
    df_feat_offset = pd.DataFrame(feat_results).sort_values("R2", ascending=False)
    
    # Multivariate models
    # A. Structural context features only (true complex-level properties)
    ctx_feats = [c for c in c_df.columns if c.startswith('ctx_')]
    X_ctx_c = c_df[ctx_feats].values
    y_pred_ctx_multi = np.zeros(len(c_df))
    for tr, val in logo.split(X_ctx_c, y_c, groups=clusters_c):
        scaler = StandardScaler().fit(X_ctx_c[tr])
        lr = Ridge(alpha=100.0).fit(scaler.transform(X_ctx_c[tr]), y_c[tr])
        y_pred_ctx_multi[val] = lr.predict(scaler.transform(X_ctx_c[val]))
    sse_ctx = float(np.sum((y_c - y_pred_ctx_multi)**2))
    r2_ctx = 1.0 - (sse_ctx / sst_c)
    pr_ctx = float(pearsonr(y_c, y_pred_ctx_multi)[0]) if np.std(y_pred_ctx_multi) > 1e-8 else 0.0
    
    # B. All features multivariate Ridge
    X_all_c = c_df[all_candidate_feats].values
    y_pred_all_multi = np.zeros(len(c_df))
    for tr, val in logo.split(X_all_c, y_c, groups=clusters_c):
        scaler = StandardScaler().fit(X_all_c[tr])
        lr = Ridge(alpha=200.0).fit(scaler.transform(X_all_c[tr]), y_c[tr])
        y_pred_all_multi[val] = lr.predict(scaler.transform(X_all_c[val]))
    sse_all = float(np.sum((y_c - y_pred_all_multi)**2))
    r2_all = 1.0 - (sse_all / sst_c)
    pr_all = float(pearsonr(y_c, y_pred_all_multi)[0]) if np.std(y_pred_all_multi) > 1e-8 else 0.0
    
    # Bootstrap CI for best models
    rng_b = np.random.RandomState(42)
    boot_r2_ctx = []
    boot_r2_all = []
    unique_cl = np.unique(clusters_c)
    n_cl = len(unique_cl)
    cl_indices = {cl: np.where(clusters_c == cl)[0] for cl in unique_cl}
    
    for _ in range(2000):
        s_cl = rng_b.choice(unique_cl, size=n_cl, replace=True)
        idx = np.concatenate([cl_indices[cl] for cl in s_cl])
        yt = y_c[idx]
        sst = np.sum((yt - np.mean(yt))**2)
        if sst > 1e-8:
            boot_r2_ctx.append(1.0 - (np.sum((yt - y_pred_ctx_multi[idx])**2) / sst))
            boot_r2_all.append(1.0 - (np.sum((yt - y_pred_all_multi[idx])**2) / sst))
        else:
            boot_r2_ctx.append(0.0)
            boot_r2_all.append(0.0)
            
    between_records = [
        {
            "Model": "Multivariate Ridge (19 Structural Context Features)",
            "Evaluation": "Leave-Cluster-Out (88 cluster_30 groups)",
            "SSE": round(sse_ctx, 4),
            "SST": round(sst_c, 4),
            "R2": round(r2_ctx, 4),
            "R2_95CI": f"[{float(np.percentile(boot_r2_ctx, 2.5)):.4f}, {float(np.percentile(boot_r2_ctx, 97.5)):.4f}]",
            "Pearson_r": round(pr_ctx, 4)
        },
        {
            "Model": "Multivariate Ridge (All Aggregated Features)",
            "Evaluation": "Leave-Cluster-Out (88 cluster_30 groups)",
            "SSE": round(sse_all, 4),
            "SST": round(sst_c, 4),
            "R2": round(r2_all, 4),
            "R2_95CI": f"[{float(np.percentile(boot_r2_all, 2.5)):.4f}, {float(np.percentile(boot_r2_all, 97.5)):.4f}]",
            "Pearson_r": round(pr_all, 4)
        },
        {
            "Model": f"Best Single Feature ({df_feat_offset.iloc[0]['feature']})",
            "Evaluation": "Leave-Cluster-Out (88 cluster_30 groups)",
            "SSE": round(float(np.sum((y_c - y_pred_f)**2)), 4),
            "SST": round(sst_c, 4),
            "R2": round(float(df_feat_offset.iloc[0]['R2']), 4),
            "R2_95CI": "N/A",
            "Pearson_r": round(float(df_feat_offset.iloc[0]['pearson_r']), 4)
        }
    ]
    
    df_between = pd.DataFrame(between_records)
    print(df_between.to_string(index=False))
    df_between.to_csv("results/stage105/STAGE105_BETWEEN_COMPLEX_SIGNAL_T.csv", index=False)
    
    # 6. Save Step 3 Summary
    step3_summary = {
        "within_complex_eval": within_records,
        "between_complex_offset_eval": between_records,
        "top_5_offset_features": df_feat_offset.head(5).to_dict(orient="records"),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open("results/stage105/STAGE105_STEP3_SUMMARY.json", "w") as f:
        json.dump(step3_summary, f, indent=2)
    print("\nSaved Step 3 summary to results/stage105/STAGE105_STEP3_SUMMARY.json")

if __name__ == "__main__":
    main()
