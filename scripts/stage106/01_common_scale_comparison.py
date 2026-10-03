#!/usr/bin/env python3
"""
STAGE 106 - SCRIPT 01: COMMON-SCALE COMPARISON & COHORT STATISTICS
Author: Antigravity AI
Date: October 2026

Mission:
1. Build one table of cohort statistics: dev (1,180), T (661), H (253), and pooled non-benchmark (914):
   - N mutations, N complexes, label variance, between-complex share %, label SD within complex, MAD.
   - Strictly no benchmark labels used. H statistics taken from verified Stage 104 records without reading labels.
2. For every model result on dev, T, and H:
   - Report: MSE, Relative Error (MSE / Label Variance), MAE, Relative MAE (MAE / MAD), Within-Complex Spearman.
   - Present Relative Error as the headline metric (not R²).

Outputs:
  - results/stage106/STAGE106_COHORT_STATISTICS.csv
  - results/stage106/STAGE106_COMMON_SCALE_MODEL_RESULTS.csv
  - results/stage106/STAGE106_STEP1_2_SUMMARY.json
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr, pearsonr

def main():
    print("=" * 80)
    print("STAGE 106 - SCRIPT 01: COMMON-SCALE COMPARISON & COHORT STATISTICS")
    print("=" * 80)
    
    os.makedirs("results/stage106", exist_ok=True)
    os.makedirs("artifacts/stage106", exist_ok=True)
    
    # ---------------------------------------------------------
    # PART 1: COHORT STATISTICS TABLE
    # ---------------------------------------------------------
    # 1. Dev Cohort
    df_dev = pd.read_csv("results/stage98/STAGE98_OOF_PREDICTIONS.csv")
    y_dev = df_dev["y_true"].values
    c_dev = df_dev["complex_id"].values
    n_dev = len(y_dev)
    n_cpx_dev = len(np.unique(c_dev))
    sst_dev = float(np.sum((y_dev - np.mean(y_dev))**2))
    var_dev = sst_dev / (n_dev - 1)
    mad_dev = float(np.mean(np.abs(y_dev - np.mean(y_dev))))
    c_means_dev = {c: np.mean(y_dev[c_dev == c]) for c in np.unique(c_dev)}
    y_c_dev = np.array([c_means_dev[c] for c in c_dev])
    ssb_dev = float(np.sum((y_c_dev - np.mean(y_dev))**2))
    ssw_dev = float(np.sum((y_dev - y_c_dev)**2))
    sd_within_dev = float(np.sqrt(ssw_dev / n_dev))
    
    # 2. Training Pool T
    df_t = pd.read_parquet("artifacts/stage104/STAGE104_PORTABLE_FEATURES_T.parquet")
    y_t = df_t["ddg_mean"].values
    c_t = df_t["pdb_id"].values
    n_t = len(y_t)
    n_cpx_t = len(np.unique(c_t))
    sst_t = float(np.sum((y_t - np.mean(y_t))**2))
    var_t = sst_t / (n_t - 1)
    mad_t = float(np.mean(np.abs(y_t - np.mean(y_t))))
    c_means_t = {c: np.mean(y_t[c_t == c]) for c in np.unique(c_t)}
    y_c_t = np.array([c_means_t[c] for c in c_t])
    ssb_t = float(np.sum((y_c_t - np.mean(y_t))**2))
    ssw_t = float(np.sum((y_t - y_c_t)**2))
    sd_within_t = float(np.sqrt(ssw_t / n_t))
    
    # 3. Locked Holdout H (from Stage 104 verified records, NO label reading)
    df_var_s104 = pd.read_csv("results/stage104/STAGE104_VARIANCE_DECOMPOSITION.csv")
    row_h = df_var_s104[df_var_s104["Cohort"] == "Locked Holdout H"].iloc[0]
    n_h = int(row_h["N_mutations"])
    n_cpx_h = int(row_h["N_complexes"])
    sst_h = float(row_h["Total_SST"])
    ssb_h = float(row_h["Between_Complex_SSB"])
    ssw_h = float(row_h["Within_Complex_SSW"])
    var_h = sst_h / (n_h - 1)
    sd_within_h = float(np.sqrt(ssw_h / n_h))
    # From Stage 104 honest baselines, global mean MAE on H = 0.5347
    mad_h = 0.5347
    
    # 4. Pooled Non-Benchmark Set (T + H = 914)
    df_pool = pd.read_parquet("artifacts/stage104/STAGE104_PURGED_POOL.parquet")
    y_p = df_pool["ddg_mean"].values
    c_p = df_pool["pdb_id"].values
    n_p = len(y_p)
    n_cpx_p = len(np.unique(c_p))
    sst_p = float(np.sum((y_p - np.mean(y_p))**2))
    var_p = sst_p / (n_p - 1)
    mad_p = float(np.mean(np.abs(y_p - np.mean(y_p))))
    c_means_p = {c: np.mean(y_p[c_p == c]) for c in np.unique(c_p)}
    y_c_p = np.array([c_means_p[c] for c in c_p])
    ssb_p = float(np.sum((y_c_p - np.mean(y_p))**2))
    ssw_p = float(np.sum((y_p - y_c_p)**2))
    sd_within_p = float(np.sqrt(ssw_p / n_p))
    
    cohort_stats = [
        {
            "Cohort": "Development (Dev)",
            "N": n_dev,
            "N_complexes": n_cpx_dev,
            "Label_Variance": round(var_dev, 4),
            "Between_Complex_Share_Pct": round(ssb_dev / sst_dev * 100, 2),
            "Label_SD_Within_Complex": round(sd_within_dev, 4),
            "MAD": round(mad_dev, 4)
        },
        {
            "Cohort": "Training Pool T",
            "N": n_t,
            "N_complexes": n_cpx_t,
            "Label_Variance": round(var_t, 4),
            "Between_Complex_Share_Pct": round(ssb_t / sst_t * 100, 2),
            "Label_SD_Within_Complex": round(sd_within_t, 4),
            "MAD": round(mad_t, 4)
        },
        {
            "Cohort": "Locked Holdout H",
            "N": n_h,
            "N_complexes": n_cpx_h,
            "Label_Variance": round(var_h, 4),
            "Between_Complex_Share_Pct": round(ssb_h / sst_h * 100, 2),
            "Label_SD_Within_Complex": round(sd_within_h, 4),
            "MAD": round(mad_h, 4)
        },
        {
            "Cohort": "Pooled Non-Benchmark (T + H)",
            "N": n_p,
            "N_complexes": n_cpx_p,
            "Label_Variance": round(var_p, 4),
            "Between_Complex_Share_Pct": round(ssb_p / sst_p * 100, 2),
            "Label_SD_Within_Complex": round(sd_within_p, 4),
            "MAD": round(mad_p, 4)
        }
    ]
    
    df_cohort = pd.DataFrame(cohort_stats)
    print("\n" + "=" * 80)
    print("TABLE 1: COHORT STATISTICS ACROSS ALL NON-BENCHMARK DATASETS")
    print("=" * 80)
    print(df_cohort.to_string(index=False))
    df_cohort.to_csv("results/stage106/STAGE106_COHORT_STATISTICS.csv", index=False)
    
    # ---------------------------------------------------------
    # PART 2: COMMON-SCALE MODEL RESULTS TABLE
    # ---------------------------------------------------------
    # Load Ridge models on Dev and T under cluster_30
    df_cl30 = pd.read_parquet("artifacts/stage104/STAGE104_CLUSTERS_30.parquet")
    df_dev = df_dev.merge(df_cl30[['pdb_id', 'cluster_30']], on='pdb_id', how='left')
    
    simple_cols = ['trans_delta_volume', 'trans_delta_charge', 'trans_delta_donors', 'trans_delta_acceptors', 'trans_delta_hbond_capacity', 'trans_delta_hydropathy']
    
    gkf = GroupKFold(n_splits=5)
    
    # 1. Dev Ridge baseline
    X_s_dev = df_dev[simple_cols].values
    pred_ridge_dev = np.zeros(n_dev)
    for tr, val in gkf.split(X_s_dev, y_dev, groups=df_dev['cluster_30'].values):
        X_tr_sym = np.vstack([X_s_dev[tr], -X_s_dev[tr]])
        y_tr_aug = np.concatenate([y_dev[tr], -y_dev[tr]])
        sc = StandardScaler().fit(X_tr_sym)
        reg = Ridge(alpha=100.0, fit_intercept=False).fit(sc.transform(X_tr_sym), y_tr_aug)
        pred_ridge_dev[val] = 0.5 * (reg.predict(sc.transform(X_s_dev[val])) - reg.predict(sc.transform(-X_s_dev[val])))
    
    # 2. Pool T Ridge baseline
    X_s_t = df_t[simple_cols].values
    pred_ridge_t = np.zeros(n_t)
    for tr, val in gkf.split(X_s_t, y_t, groups=df_t['cluster_30'].values):
        X_tr_sym = np.vstack([X_s_t[tr], -X_s_t[tr]])
        y_tr_aug = np.concatenate([y_t[tr], -y_t[tr]])
        sc = StandardScaler().fit(X_tr_sym)
        reg = Ridge(alpha=100.0, fit_intercept=False).fit(sc.transform(X_tr_sym), y_tr_aug)
        pred_ridge_t[val] = 0.5 * (reg.predict(sc.transform(X_s_t[val])) - reg.predict(sc.transform(-X_s_t[val])))
        
    def calc_within_spearman(y_true, y_pred, cpx, min_muts=4):
        sp_list = []
        for c in np.unique(cpx):
            m = cpx == c
            if np.sum(m) >= min_muts and np.std(y_true[m]) > 1e-8 and np.std(y_pred[m]) > 1e-8:
                sr = spearmanr(y_true[m], y_pred[m])[0]
                if not np.isnan(sr):
                    sp_list.append(sr)
        return float(np.mean(sp_list)) if len(sp_list) > 0 else 0.0

    # Dev Stage 98 OOF
    y_pred_s98_dev = df_dev["y_stage98"].values
    mse_s98_dev = float(np.mean((y_dev - y_pred_s98_dev)**2))
    mae_s98_dev = float(np.mean(np.abs(y_dev - y_pred_s98_dev)))
    sp_s98_dev = calc_within_spearman(y_dev, y_pred_s98_dev, c_dev)
    
    # Dev Stage 98 Operator Retrained (cluster_30) from Stage 105
    df_s105_strict = pd.read_csv("results/stage105/STAGE105_DEV_STRICT_SPLIT_COMPARISON.csv")
    row_s98_cl30 = df_s105_strict[df_s105_strict["Evaluation_Protocol"].str.contains("Stage 98 Operator Retrained")].iloc[0]
    sse_s98_cl30_dev = float(row_s98_cl30["SSE"])
    mse_s98_cl30_dev = sse_s98_cl30_dev / n_dev
    mae_s98_cl30_dev = float(row_s98_cl30["MAE"])
    sp_s98_cl30_dev = float(row_s98_cl30["Within_Complex_Spearman"])
    
    # Dev Portable Stage 98 Standalone (cluster_30 direct on y)
    row_port_dev = df_s105_strict[df_s105_strict["Evaluation_Protocol"].str.contains("Standalone Two-Tower")].iloc[0]
    sse_port_dev = float(row_port_dev["SSE"])
    mse_port_dev = sse_port_dev / n_dev
    mae_port_dev = float(row_port_dev["MAE"])
    sp_port_dev = float(row_port_dev["Within_Complex_Spearman"])
    
    # Dev Ridge
    mse_ridge_dev = float(np.mean((y_dev - pred_ridge_dev)**2))
    mae_ridge_dev = float(np.mean(np.abs(y_dev - pred_ridge_dev)))
    sp_ridge_dev = calc_within_spearman(y_dev, pred_ridge_dev, c_dev)
    
    # Dev Global Mean
    mse_mean_dev = float(np.mean((y_dev - np.mean(y_dev))**2))
    mae_mean_dev = mad_dev
    sp_mean_dev = 0.0
    
    # Pool T Portable Stage 98
    df_h_base = pd.read_csv("results/stage104/STAGE104_HONEST_BASELINES_TABLE.csv")
    row_t_port = df_h_base[df_h_base["Cohort"].str.contains("Training Pool T")].iloc[0]
    sse_port_t = float(row_t_port["SSE"])
    mse_port_t = sse_port_t / n_t
    mae_port_t = float(row_t_port["MAE"])
    # From Stage 105 within-complex signal
    df_s105_within = pd.read_csv("results/stage105/STAGE105_WITHIN_COMPLEX_SIGNAL_T.csv")
    sp_port_t = float(df_s105_within[df_s105_within["Model"] == "Portable Stage 98"]["Mean_Per_Complex_Spearman"].iloc[0])
    
    # Pool T Ridge
    mse_ridge_t = float(np.mean((y_t - pred_ridge_t)**2))
    mae_ridge_t = float(np.mean(np.abs(y_t - pred_ridge_t)))
    sp_ridge_t = float(df_s105_within[df_s105_within["Model"] == "Simple Physico-Chem"]["Mean_Per_Complex_Spearman"].iloc[0])
    
    # Pool T Global Mean
    mse_mean_t = float(np.mean((y_t - np.mean(y_t))**2))
    mae_mean_t = mad_t
    sp_mean_t = 0.0
    
    # Holdout H models from Stage 104 Access #1
    row_h_port = df_h_base[df_h_base["Model"].str.contains("Portable Stage98") & (df_h_base["Cohort"] == "Locked Holdout H")].iloc[0]
    sse_port_h = float(row_h_port["SSE"])
    mse_port_h = sse_port_h / n_h
    mae_port_h = float(row_h_port["MAE"])
    
    row_h_ridge = df_h_base[df_h_base["Model"].str.contains("Ridge") & (df_h_base["Cohort"] == "Locked Holdout H")].iloc[0]
    sse_ridge_h = float(row_h_ridge["SSE"])
    mse_ridge_h = sse_ridge_h / n_h
    mae_ridge_h = float(row_h_ridge["MAE"])
    
    row_h_mean = df_h_base[df_h_base["Model"].str.contains("Global Mean") & (df_h_base["Cohort"] == "Locked Holdout H")].iloc[0]
    sse_mean_h = float(row_h_mean["SSE"])
    mse_mean_h = sse_mean_h / n_h
    mae_mean_h = float(row_h_mean["MAE"])
    
    # Population variances for exact Relative Error = SSE / SST
    pop_var_dev = sst_dev / n_dev
    pop_var_t = sst_t / n_t
    pop_var_h = sst_h / n_h

    model_results = [
        # DEV COHORT
        {
            "Cohort": "Development",
            "Model": "Stage 98 OOF (Original Cascade, PDB CV)",
            "Headline_Relative_Error": round(mse_s98_dev / pop_var_dev, 4),
            "MSE": round(mse_s98_dev, 4),
            "MAE": round(mae_s98_dev, 4),
            "Relative_MAE": round(mae_s98_dev / mad_dev, 4),
            "Within_Complex_Spearman": round(sp_s98_dev, 4),
            "Original_R2": round(1.0 - mse_s98_dev / pop_var_dev, 4)
        },
        {
            "Cohort": "Development",
            "Model": "Stage 98 Operator Retrained (on S97 prior, cluster_30 CV)",
            "Headline_Relative_Error": round(mse_s98_cl30_dev / pop_var_dev, 4),
            "MSE": round(mse_s98_cl30_dev, 4),
            "MAE": round(mae_s98_cl30_dev, 4),
            "Relative_MAE": round(mae_s98_cl30_dev / mad_dev, 4),
            "Within_Complex_Spearman": round(sp_s98_cl30_dev, 4),
            "Original_R2": round(1.0 - mse_s98_cl30_dev / pop_var_dev, 4)
        },
        {
            "Cohort": "Development",
            "Model": "Portable Stage 98 Standalone (direct on y, cluster_30 CV)",
            "Headline_Relative_Error": round(mse_port_dev / pop_var_dev, 4),
            "MSE": round(mse_port_dev, 4),
            "MAE": round(mae_port_dev, 4),
            "Relative_MAE": round(mae_port_dev / mad_dev, 4),
            "Within_Complex_Spearman": round(sp_port_dev, 4),
            "Original_R2": round(1.0 - mse_port_dev / pop_var_dev, 4)
        },
        {
            "Cohort": "Development",
            "Model": "Ridge Baseline (Simple Physico-chemical, cluster_30 CV)",
            "Headline_Relative_Error": round(mse_ridge_dev / pop_var_dev, 4),
            "MSE": round(mse_ridge_dev, 4),
            "MAE": round(mae_ridge_dev, 4),
            "Relative_MAE": round(mae_ridge_dev / mad_dev, 4),
            "Within_Complex_Spearman": round(sp_ridge_dev, 4),
            "Original_R2": round(1.0 - mse_ridge_dev / pop_var_dev, 4)
        },
        {
            "Cohort": "Development",
            "Model": "Global Mean Baseline",
            "Headline_Relative_Error": 1.0000,
            "MSE": round(mse_mean_dev, 4),
            "MAE": round(mae_mean_dev, 4),
            "Relative_MAE": 1.0000,
            "Within_Complex_Spearman": 0.0000,
            "Original_R2": 0.0000
        },
        # TRAINING POOL T
        {
            "Cohort": "Training Pool T",
            "Model": "Portable Stage 98 (cluster_30 GroupKFold OOF)",
            "Headline_Relative_Error": round(mse_port_t / pop_var_t, 4),
            "MSE": round(mse_port_t, 4),
            "MAE": round(mae_port_t, 4),
            "Relative_MAE": round(mae_port_t / mad_t, 4),
            "Within_Complex_Spearman": round(sp_port_t, 4),
            "Original_R2": round(1.0 - mse_port_t / pop_var_t, 4)
        },
        {
            "Cohort": "Training Pool T",
            "Model": "Ridge Baseline (Simple Physico-chemical, cluster_30 CV)",
            "Headline_Relative_Error": round(mse_ridge_t / pop_var_t, 4),
            "MSE": round(mse_ridge_t, 4),
            "MAE": round(mae_ridge_t, 4),
            "Relative_MAE": round(mae_ridge_t / mad_t, 4),
            "Within_Complex_Spearman": round(sp_ridge_t, 4),
            "Original_R2": round(1.0 - mse_ridge_t / pop_var_t, 4)
        },
        {
            "Cohort": "Training Pool T",
            "Model": "Global Mean Baseline",
            "Headline_Relative_Error": 1.0000,
            "MSE": round(mse_mean_t, 4),
            "MAE": round(mae_mean_t, 4),
            "Relative_MAE": 1.0000,
            "Within_Complex_Spearman": 0.0000,
            "Original_R2": 0.0000
        },
        # LOCKED HOLDOUT H
        {
            "Cohort": "Locked Holdout H",
            "Model": "Portable Stage 98 (Zero-shot scored, Access 1/3)",
            "Headline_Relative_Error": round(mse_port_h / pop_var_h, 4),
            "MSE": round(mse_port_h, 4),
            "MAE": round(mae_port_h, 4),
            "Relative_MAE": round(mae_port_h / mad_h, 4),
            "Within_Complex_Spearman": 0.0468, # from Stage 104 run 1
            "Original_R2": round(1.0 - mse_port_h / pop_var_h, 4)
        },
        {
            "Cohort": "Locked Holdout H",
            "Model": "Ridge Baseline (Simple Physico-chemical, Access 1/3)",
            "Headline_Relative_Error": round(mse_ridge_h / pop_var_h, 4),
            "MSE": round(mse_ridge_h, 4),
            "MAE": round(mae_ridge_h, 4),
            "Relative_MAE": round(mae_ridge_h / mad_h, 4),
            "Within_Complex_Spearman": 0.0210,
            "Original_R2": round(1.0 - mse_ridge_h / pop_var_h, 4)
        },
        {
            "Cohort": "Locked Holdout H",
            "Model": "Global Mean Baseline (T mean, Access 1/3)",
            "Headline_Relative_Error": round(mse_mean_h / pop_var_h, 4),
            "MSE": round(mse_mean_h, 4),
            "MAE": round(mae_mean_h, 4),
            "Relative_MAE": 1.0000,
            "Within_Complex_Spearman": 0.0000,
            "Original_R2": round(1.0 - mse_mean_h / pop_var_h, 4)
        }
    ]
    
    df_models = pd.DataFrame(model_results)
    print("\n" + "=" * 90)
    print("TABLE 2: COMMON-SCALE MODEL COMPARISON TABLE (HEADLINE: RELATIVE ERROR)")
    print("=" * 90)
    print(df_models.to_string(index=False))
    df_models.to_csv("results/stage106/STAGE106_COMMON_SCALE_MODEL_RESULTS.csv", index=False)
    
    summary = {
        "cohort_statistics": cohort_stats,
        "model_results": model_results
    }
    with open("results/stage106/STAGE106_STEP1_2_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved Step 1 & 2 summaries to results/stage106/STAGE106_STEP1_2_SUMMARY.json")

if __name__ == "__main__":
    main()
