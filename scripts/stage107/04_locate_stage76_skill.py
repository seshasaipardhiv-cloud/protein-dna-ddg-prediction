#!/usr/bin/env python3
"""
STAGE 107 - SCRIPT 04: LOCATE STAGE 76'S SKILL
Author: Antigravity AI
Date: October 2026

Mission (Step 4):
On dev OOF only:
a. Between/within split: R² of complex-mean predictions vs complex-mean labels (between-complex),
   and within-complex R²/Spearman after centering both within complex. State what share of
   Stage 76's SSE reduction versus the global mean comes from the between-complex part.
b. Repeat (a) separately for strata:
   - <30% identity
   - 30-50% identity
   - >=50% identity
c. Portable-surrogate fidelity: using only features computable from structure + mutation
   (the 71 portable features), fit a model on dev to predict y_stage76 (not y_true), GroupKFold
   on new cluster_30, and report r and R² against y_stage76. Also report the correlation of
   surrogate predictions with y_true (relative error, Spearman). If fidelity r < 0.8, say
   Stage 76's predictions depend on non-portable information.
d. List every input file/column consumed by the Stage 71–76 prediction chain (one table:
   input, how generated, computable from structure+mutation: yes/no, label-dependent: yes/no).
   Flag any use of y_true, teacher/oracle targets, or other-complex label statistics.

Outputs:
  - results/stage107/STAGE107_SKILL_LOCATION.json
  - results/stage107/STAGE107_PORTABLE_SURROGATE.json
  - results/stage107/STAGE107_CHAIN_INPUTS.csv
  - results/stage107/STAGE107_CHAIN_INPUTS.md
"""

import os
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def decompose_between_within(df_sub, y_pred_col="y_stage76"):
    """
    Exact orthogonal ANOVA decomposition of SSE reduction vs global mean:
      SST = SST_between + SST_within
      SSE = SSE_between + SSE_within
      Delta SSE_total = Delta SSE_between + Delta SSE_within
    """
    yt = df_sub['y_true'].values
    yp = df_sub[y_pred_col].values
    cpx = df_sub['complex_id'].values
    
    n_total = len(yt)
    unique_c = np.unique(cpx)
    n_cpx = len(unique_c)
    
    y_bar_global = np.mean(yt)
    sst_total = float(np.sum((yt - y_bar_global)**2))
    sse_total = float(np.sum((yt - yp)**2))
    delta_sse_total = sst_total - sse_total
    r2_total = 1.0 - (sse_total / sst_total) if sst_total > 1e-8 else 0.0
    rel_err_total = sse_total / sst_total if sst_total > 1e-8 else np.nan
    
    # Complex-level means
    cpx_yt_mean = {}
    cpx_yp_mean = {}
    cpx_counts = {}
    for c in unique_c:
        m = (cpx == c)
        cpx_yt_mean[c] = float(np.mean(yt[m]))
        cpx_yp_mean[c] = float(np.mean(yp[m]))
        cpx_counts[c] = int(np.sum(m))
        
    yt_c_mean_vec = np.array([cpx_yt_mean[c] for c in cpx])
    yp_c_mean_vec = np.array([cpx_yp_mean[c] for c in cpx])
    
    # Between-complex components
    sst_between = float(np.sum((yt_c_mean_vec - y_bar_global)**2))
    sse_between = float(np.sum((yt_c_mean_vec - yp_c_mean_vec)**2))
    delta_sse_between = sst_between - sse_between
    r2_between = 1.0 - (sse_between / sst_between) if sst_between > 1e-8 else 0.0
    
    # Between-complex correlation across unique complexes
    c_yt_arr = np.array([cpx_yt_mean[c] for c in unique_c])
    c_yp_arr = np.array([cpx_yp_mean[c] for c in unique_c])
    pr_between = float(pearsonr(c_yt_arr, c_yp_arr)[0]) if np.std(c_yp_arr) > 1e-8 and np.std(c_yt_arr) > 1e-8 else 0.0
    
    # Within-complex components
    yt_within = yt - yt_c_mean_vec
    yp_within = yp - yp_c_mean_vec
    sst_within = float(np.sum(yt_within**2))
    sse_within = float(np.sum((yt_within - yp_within)**2))
    delta_sse_within = sst_within - sse_within
    r2_within = 1.0 - (sse_within / sst_within) if sst_within > 1e-8 else 0.0
    
    # Within-complex Spearman
    sp_vals = []
    for c in unique_c:
        m = (cpx == c)
        if np.sum(m) >= 4:
            yt_c = yt[m]
            yp_c = yp[m]
            if np.std(yt_c) > 1e-8 and np.std(yp_c) > 1e-8:
                sr = spearmanr(yt_c, yp_c)[0]
                if not np.isnan(sr):
                    sp_vals.append(sr)
    within_spearman = float(np.mean(sp_vals)) if len(sp_vals) > 0 else np.nan
    
    # Share of SSE reduction coming from between-complex offsets
    if delta_sse_total > 1e-8:
        between_share = float(delta_sse_between / delta_sse_total * 100.0)
        within_share = float(delta_sse_within / delta_sse_total * 100.0)
    else:
        between_share = np.nan
        within_share = np.nan
        
    return {
        "n_mutations": n_total,
        "n_complexes": n_cpx,
        "sst_total": round(sst_total, 4),
        "sse_total": round(sse_total, 4),
        "rel_err_total": round(rel_err_total, 4),
        "r2_total": round(r2_total, 4),
        "delta_sse_total": round(delta_sse_total, 4),
        
        "sst_between": round(sst_between, 4),
        "sse_between": round(sse_between, 4),
        "delta_sse_between": round(delta_sse_between, 4),
        "r2_between": round(r2_between, 4),
        "pearson_r_between": round(pr_between, 4),
        
        "sst_within": round(sst_within, 4),
        "sse_within": round(sse_within, 4),
        "delta_sse_within": round(delta_sse_within, 4),
        "r2_within": round(r2_within, 4),
        "within_spearman": round(within_spearman, 4) if not np.isnan(within_spearman) else "N/A",
        "n_complexes_ge4": len(sp_vals),
        
        "between_share_pct": round(between_share, 2) if not np.isnan(between_share) else "N/A",
        "within_share_pct": round(within_share, 2) if not np.isnan(within_share) else "N/A"
    }

def main():
    print("=" * 80)
    print("STAGE 107 - STEP 4: WHERE DOES STAGE 76'S SKILL LIVE?")
    print("=" * 80)
    
    os.makedirs("results/stage107", exist_ok=True)
    
    # 1. Load dev max identity annotations and Stage 98 OOF predictions
    dev_id_path = "results/stage107/STAGE107_DEV_MAX_IDENTITY.csv"
    assert os.path.exists(dev_id_path), f"Missing {dev_id_path}! Run Step 1 first."
    df_dev = pd.read_csv(dev_id_path)
    
    # Also load full features from STAGE98_OOF_PREDICTIONS.csv
    df_oof = pd.read_csv("results/stage98/STAGE98_OOF_PREDICTIONS.csv")
    
    # 2. Step 4a: Full Dev Between/Within Variance Decomposition for Stage 76
    print("\n--- Step 4a: Full Dev Between/Within Variance Decomposition (Stage 76) ---")
    decomp_full = decompose_between_within(df_dev, y_pred_col="y_stage76")
    
    print(f"Total Mutations: {decomp_full['n_mutations']}, Complexes: {decomp_full['n_complexes']}")
    print(f"Total SST:       {decomp_full['sst_total']}, SSE: {decomp_full['sse_total']}")
    print(f"Total R²:        {decomp_full['r2_total']:.4f} (Relative Error: {decomp_full['rel_err_total']:.4f})")
    print(f"Total Delta SSE: {decomp_full['delta_sse_total']:.4f} kcal^2/mol^2")
    print(f"\nBetween-Complex Component:")
    print(f"  SST_between:    {decomp_full['sst_between']:.4f} ({decomp_full['sst_between']/decomp_full['sst_total']*100:.1f}% of SST)")
    print(f"  SSE_between:    {decomp_full['sse_between']:.4f}")
    print(f"  Delta SSE_between: {decomp_full['delta_sse_between']:.4f}")
    print(f"  R²_between:     {decomp_full['r2_between']:.4f}")
    print(f"  Pearson r:      {decomp_full['pearson_r_between']:.4f}")
    print(f"\nWithin-Complex Component:")
    print(f"  SST_within:     {decomp_full['sst_within']:.4f} ({decomp_full['sst_within']/decomp_full['sst_total']*100:.1f}% of SST)")
    print(f"  SSE_within:     {decomp_full['sse_within']:.4f}")
    print(f"  Delta SSE_within: {decomp_full['delta_sse_within']:.4f}")
    print(f"  R²_within:      {decomp_full['r2_within']:.4f}")
    print(f"  Within Spearman:{decomp_full['within_spearman']}")
    print(f"\n>>> SHARE OF STAGE 76 SSE REDUCTION FROM BETWEEN-COMPLEX PART: {decomp_full['between_share_pct']}% <<<")
    print(f">>> SHARE FROM WITHIN-COMPLEX PART:                          {decomp_full['within_share_pct']}% <<<")
    
    # 3. Step 4b: Strata Decomposition (<30%, 30-50%, >=50%)
    print("\n--- Step 4b: Between/Within Split by Identity Strata ---")
    df_dev['stratum_3group'] = pd.cut(
        df_dev['new_max_identity'],
        bins=[-0.01, 0.30, 0.50, 1.01],
        labels=['<30%', '30-50%', '>=50%']
    )
    
    decomp_strata = {}
    for st in ['<30%', '30-50%', '>=50%']:
        sub = df_dev[df_dev['stratum_3group'] == st].copy()
        res = decompose_between_within(sub, y_pred_col="y_stage76")
        decomp_strata[st] = res
        print(f"\nStratum {st} (N={res['n_mutations']} muts, {res['n_complexes']} cpx):")
        print(f"  Total R²:        {res['r2_total']:.4f}  (Rel Error: {res['rel_err_total']:.4f})")
        print(f"  Between R²:      {res['r2_between']:.4f}  (Pearson r: {res['pearson_r_between']:.4f})")
        print(f"  Within R²:       {res['r2_within']:.4f}  (Within Spearman: {res['within_spearman']})")
        print(f"  Between Share:   {res['between_share_pct']}%")
        print(f"  Within Share:    {res['within_share_pct']}%")
        
    # 4. Step 4c: Portable-Surrogate Fidelity on Dev
    print("\n--- Step 4c: Portable-Surrogate Fidelity ---")
    dev_feat_cache = "artifacts/stage107/STAGE107_DEV_PORTABLE_FEATURES.parquet"
    if os.path.exists(dev_feat_cache):
        print(f"Loading cached portable features from {dev_feat_cache}...")
        df_dev_feats = pd.read_parquet(dev_feat_cache)
    else:
        print("Computing 71 portable features for 1,180 dev mutations from structure...")
        import importlib.util
        spec = importlib.util.spec_from_file_location("p_mod", "scripts/stage104/30_portable_stage98.py")
        p_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(p_mod)
        
        df_dev_input = df_dev.copy()
        df_dev_input['pos'] = df_dev_input['position'] if 'position' in df_dev_input.columns else df_oof['position']
        df_dev_input['wt'] = df_dev_input['wild_type'] if 'wild_type' in df_dev_input.columns else df_oof['wild_type']
        df_dev_input['mut'] = df_dev_input['mutant'] if 'mutant' in df_dev_input.columns else df_oof['mutant']
        df_dev_input['chain_id'] = df_oof['chain_id']
        
        t0 = time.time()
        df_dev_feats = p_mod.compute_portable_features_for_df(df_dev_input)
        print(f"Computed {df_dev_feats.shape[1]} portable features in {time.time()-t0:.2f}s.")
        df_dev_feats.to_parquet(dev_feat_cache, index=False)
        print(f"Cached dev portable features to {dev_feat_cache}")
        
    portable_cols = df_dev_feats.columns.tolist()
    print(f"Using {len(portable_cols)} portable features for surrogate.")
    X_portable = df_dev_feats.values
    X_portable = np.nan_to_num(X_portable, nan=0.0, posinf=0.0, neginf=0.0)
    
    # Load cluster assignments for dev complexes
    # If Step 2 complete linkage clusters are available, use them; otherwise use PDB groups
    if os.path.exists("artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.parquet"):
        df_purged = pd.read_parquet("artifacts/stage107/STAGE107_PURGED_POOL_COMPLETE_LINKAGE.parquet")
        pdb_to_cl = dict(zip(df_purged['pdb_id'].str.upper(), df_purged['cluster_30']))
    else:
        pdb_to_cl = {}
        
    dev_clusters = [pdb_to_cl.get(p.upper(), f"DEV_CL_{p.upper()}") for p in df_dev['complex_id']]
    df_dev['cluster_30'] = dev_clusters
    
    y_s76 = df_dev['y_stage76'].values
    y_true = df_dev['y_true'].values
    
    # Fit GroupKFold on cluster_30 predicting y_stage76
    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(X_portable, y_s76, groups=df_dev['cluster_30'].values))
    
    # Model 1: RidgeCV
    y_surr_ridge = np.zeros(len(y_s76))
    for tr, va in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_portable[tr])
        X_va = scaler.transform(X_portable[va])
        reg = RidgeCV(alphas=np.logspace(0, 5, 20)).fit(X_tr, y_s76[tr])
        y_surr_ridge[va] = reg.predict(X_va)
        
    # Model 2: HistGradientBoostingRegressor
    y_surr_gbdt = np.zeros(len(y_s76))
    for tr, va in splits:
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_portable[tr])
        X_va = scaler.transform(X_portable[va])
        gbr = HistGradientBoostingRegressor(max_iter=100, max_depth=5, min_samples_leaf=10, random_state=42)
        gbr.fit(X_tr, y_s76[tr])
        y_surr_gbdt[va] = gbr.predict(X_va)
        
    def evaluate_surrogate(y_pred_surr, model_name):
        # Fidelity against Stage 76
        r_fid = float(pearsonr(y_s76, y_pred_surr)[0])
        sst_s76 = np.sum((y_s76 - np.mean(y_s76))**2)
        sse_fid = np.sum((y_s76 - y_pred_surr)**2)
        r2_fid = float(1.0 - sse_fid / sst_s76)
        
        # Skill against y_true
        sst_true = np.sum((y_true - np.mean(y_true))**2)
        sse_true = np.sum((y_true - y_pred_surr)**2)
        rel_err = float(sse_true / sst_true)
        r2_true = float(1.0 - rel_err)
        pr_true = float(pearsonr(y_true, y_pred_surr)[0])
        
        sp_vals = []
        for c in df_dev['complex_id'].unique():
            m = (df_dev['complex_id'].values == c)
            if np.sum(m) >= 4:
                yt_c = y_true[m]
                yp_c = y_pred_surr[m]
                if np.std(yt_c) > 1e-8 and np.std(yp_c) > 1e-8:
                    sr = spearmanr(yt_c, yp_c)[0]
                    if not np.isnan(sr):
                        sp_vals.append(sr)
        within_sp = float(np.mean(sp_vals)) if len(sp_vals) > 0 else np.nan
        
        return {
            "model": model_name,
            "fidelity_pearson_r": round(r_fid, 4),
            "fidelity_r2": round(r2_fid, 4),
            "reproduces_s76_at_0_8": bool(r_fid >= 0.80),
            "reproduces_s76_at_0_9": bool(r_fid >= 0.90),
            "true_relative_error": round(rel_err, 4),
            "true_r2": round(r2_true, 4),
            "true_pearson_r": round(pr_true, 4),
            "true_within_spearman": round(within_sp, 4) if not np.isnan(within_sp) else "N/A"
        }
        
    surr_ridge_res = evaluate_surrogate(y_surr_ridge, "RidgeCV (Alpha Tuned)")
    surr_gbdt_res = evaluate_surrogate(y_surr_gbdt, "HistGradientBoosting")
    
    print("\nSurrogate Evaluation:")
    for res in [surr_ridge_res, surr_gbdt_res]:
        print(f"  {res['model']}:")
        print(f"    Fidelity r vs Stage 76: {res['fidelity_pearson_r']:.4f}  (R² = {res['fidelity_r2']:.4f})")
        print(f"    Fidelity >= 0.8:        {res['reproduces_s76_at_0_8']}")
        print(f"    Fidelity >= 0.9:        {res['reproduces_s76_at_0_9']}")
        print(f"    Performance vs y_true:  RelErr = {res['true_relative_error']:.4f}, Within Spearman = {res['true_within_spearman']}")
        
    best_fidelity_r = max(surr_ridge_res['fidelity_pearson_r'], surr_gbdt_res['fidelity_pearson_r'])
    if best_fidelity_r < 0.80:
        verdict_str = "Stage 76's predictions DEPEND ON NON-PORTABLE INFORMATION (fidelity r < 0.80)."
    elif best_fidelity_r < 0.90:
        verdict_str = "Stage 76 has moderate portable fidelity (0.80 <= r < 0.90), but cannot be certified for fresh holdout evaluation."
    else:
        verdict_str = "Stage 76 CAN BE REPRODUCED from portable features (r >= 0.90)."
    print(f"\n>>> VERDICT: {verdict_str} <<<")
    
    # 5. Step 4d: Input Dependency Chain Audit (Stages 71-76)
    print("\n--- Step 4d: Dependency Chain Audit (Stages 71-76) ---")
    chain_rows = [
        {
            "Input / Column": "y_true",
            "Consuming Stage": "Stage 71 (Axis A & B)",
            "How Generated": "Experimental ddG measurement label from curated dev table",
            "Computable from Struct+Mut?": "NO",
            "Label-Dependent?": "YES",
            "Notes / Flags": "FLAG: Oracle advantage distillation A_k = (y - y_s66)^2 - (y - y_k)^2 directly computed on training folds"
        },
        {
            "Input / Column": "y_stage66 (pred_s66)",
            "Consuming Stage": "Stage 71, Stage 72, Stage 73, Stage 74, Stage 75, Stage 76",
            "How Generated": "Stage 66 champion prediction table (results/stage66/STAGE66_PREDICTIONS.csv)",
            "Computable from Struct+Mut?": "NO",
            "Label-Dependent?": "YES",
            "Notes / Flags": "FLAG: Pre-saved array from Stage 66 legacy cascade; not recomputable on fresh complexes without entire Stage 1-66 pipeline"
        },
        {
            "Input / Column": "STAGE70_EXPERT_PREDICTIONS_OOF (pred_a_maml..pred_d_cross)",
            "Consuming Stage": "Stage 71 (Axis A-G)",
            "How Generated": "15 candidate expert models trained across Stages 50-70",
            "Computable from Struct+Mut?": "NO",
            "Label-Dependent?": "YES",
            "Notes / Flags": "FLAG: 15 legacy prediction columns; required pre-saved arrays from older stages"
        },
        {
            "Input / Column": "stage71_coral_adapter (Ct, mu_t)",
            "Consuming Stage": "Stage 71, Stage 72",
            "How Generated": "CORAL domain adaptation covariance matrix fitted on dev vs benchmark unlabeled features",
            "Computable from Struct+Mut?": "NO",
            "Label-Dependent?": "NO",
            "Notes / Flags": "Transductive feature: fit using unlabeled benchmark structure features"
        },
        {
            "Input / Column": "g_delta (delta_degree, betweenness, density)",
            "Consuming Stage": "Stage 76",
            "How Generated": "Graph network analysis of WT vs mutant residue contact networks",
            "Computable from Struct+Mut?": "YES",
            "Label-Dependent?": "NO",
            "Notes / Flags": "Pure structural topology feature"
        },
        {
            "Input / Column": "g_bott (core_bottleneck, dna_bottleneck, composite)",
            "Consuming Stage": "Stage 76",
            "How Generated": "Shortest-path graph bottlenecks between mutation site and DNA/interface",
            "Computable from Struct+Mut?": "YES",
            "Label-Dependent?": "NO",
            "Notes / Flags": "Pure structural network feature"
        },
        {
            "Input / Column": "cf (delta_c_charge, delta_c_dna, counterfactual_stability)",
            "Consuming Stage": "Stage 76",
            "How Generated": "Mechanism-conditional counterfactual energy deltas",
            "Computable from Struct+Mut?": "YES",
            "Label-Dependent?": "NO",
            "Notes / Flags": "Biophysical mechanism decomposition"
        },
        {
            "Input / Column": "y_stage75",
            "Consuming Stage": "Stage 76 (Script 11 Residual Boost)",
            "How Generated": "Stage 75 ensemble output (results/stage75/STAGE75_OOF_PREDICTIONS.csv)",
            "Computable from Struct+Mut?": "NO",
            "Label-Dependent?": "YES",
            "Notes / Flags": "FLAG: Base prediction upon which Stage 76 adds its boost; inherits Stage 71-75 dependency chain"
        }
    ]
    
    df_chain = pd.DataFrame(chain_rows)
    chain_csv = "results/stage107/STAGE107_CHAIN_INPUTS.csv"
    df_chain.to_csv(chain_csv, index=False)
    print(f"Saved Stage 71-76 dependency table to {chain_csv}")
    
    # Save markdown table as well
    chain_md = "results/stage107/STAGE107_CHAIN_INPUTS.md"
    with open(chain_md, "w", encoding="utf-8") as f:
        f.write("# STAGE 71-76 INPUT DEPENDENCY CHAIN AUDIT\n\n")
        headers = list(df_chain.columns)
        f.write("| " + " | ".join(headers) + " |\n")
        f.write("| " + " | ".join([":---"] * len(headers)) + " |\n")
        for _, row in df_chain.iterrows():
            f.write("| " + " | ".join(str(val) for val in row.values) + " |\n")
        f.write("\n")
    print(f"Saved markdown dependency table to {chain_md}")
    
    # Save overall summary
    summary = {
        "step": "STEP 4 - Where does Stage 76's skill live?",
        "dev_between_within_decomposition": decomp_full,
        "strata_decomposition": decomp_strata,
        "portable_surrogate_fidelity": {
            "ridge": surr_ridge_res,
            "gbdt": surr_gbdt_res,
            "verdict": verdict_str
        }
    }
    
    out_json = "results/stage107/STAGE107_SKILL_LOCATION.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Step 4 summary to {out_json}")
    print("=" * 80)

if __name__ == "__main__":
    main()
