#!/usr/bin/env python3
"""
STAGE 107 - SCRIPT 03: STAGE 76 & STAGE 98 BY TRUE IDENTITY STRATUM (DEV ONLY)
Author: Antigravity AI
Date: October 2026

Mission (Step 3):
Using the saved dev OOF predictions (y_stage76, y_stage98; PDB-grouped folds as originally run),
recompute each dev mutation's max identity to the complexes in its training folds under the new metric.
For each stratum (<30%, 30–50%, 50–70%, >=70%) report:
  - N mutations, N complexes
  - Relative Error (SSE / SST_stratum using cohort's own mean)
  - MAE / MAD (MAE divided by stratum MAD)
  - Pearson r
  - Within-complex Spearman rho (complexes >= 4 mutations)
  - Complex-level bootstrap 95% CIs (2,000 resamples)
For:
  1. Stage 76
  2. Stage 98
  3. Increment (Stage 98 - Stage 76)
State whether skill changes with identity.

Outputs:
  - results/stage107/STAGE107_TRUE_HOMOLOGY_STRATIFICATION.csv
  - results/stage107/STAGE107_STEP3_SUMMARY.json
"""

import os
import json
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

def compute_metrics(y_true, y_pred, complexes, min_cpx_muts=4):
    n_mut = len(y_true)
    if n_mut == 0:
        return {
            "rel_err": np.nan, "mae_mad": np.nan, "mae": np.nan,
            "pearson_r": np.nan, "within_spearman": np.nan,
            "n_cpx_ge4": 0
        }
        
    sst = np.sum((y_true - np.mean(y_true))**2)
    sse = np.sum((y_true - y_pred)**2)
    rel_err = sse / sst if sst > 1e-8 else np.nan
    
    mad = np.mean(np.abs(y_true - np.mean(y_true)))
    mae = np.mean(np.abs(y_true - y_pred))
    mae_mad = mae / mad if mad > 1e-8 else np.nan
    
    if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8:
        pr = pearsonr(y_true, y_pred)[0]
    else:
        pr = 0.0
        
    # Within-complex Spearman
    sp_vals = []
    for c in np.unique(complexes):
        m = (complexes == c)
        if np.sum(m) >= min_cpx_muts:
            yt_c = y_true[m]
            yp_c = y_pred[m]
            if np.std(yt_c) > 1e-8 and np.std(yp_c) > 1e-8:
                sr = spearmanr(yt_c, yp_c)[0]
                if not np.isnan(sr):
                    sp_vals.append(sr)
                    
    within_sp = np.mean(sp_vals) if len(sp_vals) > 0 else np.nan
    n_cpx_ge4 = len(sp_vals)
    
    return {
        "rel_err": rel_err,
        "mae_mad": mae_mad,
        "mae": mae,
        "pearson_r": pr,
        "within_spearman": within_sp,
        "n_cpx_ge4": n_cpx_ge4
    }

def bootstrap_complex_level(df_sub, n_boot=2000, seed=42):
    rng = np.random.RandomState(seed)
    unique_c = df_sub['complex_id'].unique()
    n_c = len(unique_c)
    c_indices = {c: np.where(df_sub['complex_id'].values == c)[0] for c in unique_c}
    
    yt_all = df_sub['y_true'].values
    y76_all = df_sub['y_stage76'].values
    y98_all = df_sub['y_stage98'].values
    cx_all = df_sub['complex_id'].values
    
    boot_s76_rel = []
    boot_s76_mae_mad = []
    boot_s76_pr = []
    boot_s76_sp = []
    
    boot_s98_rel = []
    boot_s98_mae_mad = []
    boot_s98_pr = []
    boot_s98_sp = []
    
    boot_inc_rel = []
    boot_inc_mae_mad = []
    boot_inc_pr = []
    boot_inc_sp = []
    
    for _ in range(n_boot):
        sample_c = rng.choice(unique_c, size=n_c, replace=True)
        idx = np.concatenate([c_indices[c] for c in sample_c])
        
        yt = yt_all[idx]
        y76 = y76_all[idx]
        y98 = y98_all[idx]
        cx = cx_all[idx]
        
        m76 = compute_metrics(yt, y76, cx)
        m98 = compute_metrics(yt, y98, cx)
        
        boot_s76_rel.append(m76['rel_err'])
        boot_s76_mae_mad.append(m76['mae_mad'])
        boot_s76_pr.append(m76['pearson_r'])
        boot_s76_sp.append(m76['within_spearman'])
        
        boot_s98_rel.append(m98['rel_err'])
        boot_s98_mae_mad.append(m98['mae_mad'])
        boot_s98_pr.append(m98['pearson_r'])
        boot_s98_sp.append(m98['within_spearman'])
        
        # Increment: S98 - S76 (for relative error, negative means S98 improved)
        boot_inc_rel.append(m98['rel_err'] - m76['rel_err'])
        boot_inc_mae_mad.append(m98['mae_mad'] - m76['mae_mad'])
        boot_inc_pr.append(m98['pearson_r'] - m76['pearson_r'])
        if not np.isnan(m98['within_spearman']) and not np.isnan(m76['within_spearman']):
            boot_inc_sp.append(m98['within_spearman'] - m76['within_spearman'])
        else:
            boot_inc_sp.append(np.nan)
            
    def ci(arr):
        clean = [x for x in arr if not np.isnan(x)]
        if len(clean) == 0:
            return (np.nan, np.nan)
        return (float(np.percentile(clean, 2.5)), float(np.percentile(clean, 97.5)))
        
    return {
        "s76_rel_ci": ci(boot_s76_rel),
        "s76_mae_mad_ci": ci(boot_s76_mae_mad),
        "s76_pr_ci": ci(boot_s76_pr),
        "s76_sp_ci": ci(boot_s76_sp),
        
        "s98_rel_ci": ci(boot_s98_rel),
        "s98_mae_mad_ci": ci(boot_s98_mae_mad),
        "s98_pr_ci": ci(boot_s98_pr),
        "s98_sp_ci": ci(boot_s98_sp),
        
        "inc_rel_ci": ci(boot_inc_rel),
        "inc_mae_mad_ci": ci(boot_inc_mae_mad),
        "inc_pr_ci": ci(boot_inc_pr),
        "inc_sp_ci": ci(boot_inc_sp)
    }

def main():
    print("=" * 80)
    print("STAGE 107 - STEP 3: STAGE 76 & 98 BY TRUE IDENTITY STRATUM (DEV ONLY)")
    print("=" * 80)
    
    os.makedirs("results/stage107", exist_ok=True)
    
    # 1. Load dev predictions and identity annotations
    dev_max_id_path = "results/stage107/STAGE107_DEV_MAX_IDENTITY.csv"
    assert os.path.exists(dev_max_id_path), f"Missing {dev_max_id_path}! Run Step 1 first."
    df_dev = pd.read_csv(dev_max_id_path)
    
    strata_order = ['<30%', '30-50%', '50-70%', '>=70%']
    records = []
    summary_dict = {}
    
    print(f"\nTotal dev mutations: {len(df_dev)} across {df_dev['complex_id'].nunique()} complexes.")
    
    for st in strata_order:
        sub = df_dev[df_dev['identity_stratum'] == st].copy()
        n_mut = len(sub)
        n_cpx = sub['complex_id'].nunique()
        print(f"\n--- Stratum {st}: {n_mut} mutations across {n_cpx} complexes ---")
        
        if n_mut == 0:
            print("  No mutations in stratum.")
            continue
            
        yt = sub['y_true'].values
        y76 = sub['y_stage76'].values
        y98 = sub['y_stage98'].values
        cx = sub['complex_id'].values
        
        m76 = compute_metrics(yt, y76, cx)
        m98 = compute_metrics(yt, y98, cx)
        
        cis = bootstrap_complex_level(sub, n_boot=2000, seed=42)
        
        delta_rel = m98['rel_err'] - m76['rel_err']
        delta_mae_mad = m98['mae_mad'] - m76['mae_mad']
        delta_pr = m98['pearson_r'] - m76['pearson_r']
        delta_sp = m98['within_spearman'] - m76['within_spearman'] if not np.isnan(m98['within_spearman']) and not np.isnan(m76['within_spearman']) else np.nan
        
        print(f"  Stage 76:")
        print(f"    Relative Error: {m76['rel_err']:.4f}  [95% CI: {cis['s76_rel_ci'][0]:.4f}, {cis['s76_rel_ci'][1]:.4f}]")
        print(f"    MAE/MAD:        {m76['mae_mad']:.4f}  [95% CI: {cis['s76_mae_mad_ci'][0]:.4f}, {cis['s76_mae_mad_ci'][1]:.4f}]")
        print(f"    Pearson r:      {m76['pearson_r']:.4f}  [95% CI: {cis['s76_pr_ci'][0]:.4f}, {cis['s76_pr_ci'][1]:.4f}]")
        print(f"    Within Spearman:{m76['within_spearman']:.4f}  [95% CI: {cis['s76_sp_ci'][0]:.4f}, {cis['s76_sp_ci'][1]:.4f}] (N_ge4={m76['n_cpx_ge4']})")
        
        print(f"  Stage 98:")
        print(f"    Relative Error: {m98['rel_err']:.4f}  [95% CI: {cis['s98_rel_ci'][0]:.4f}, {cis['s98_rel_ci'][1]:.4f}]")
        print(f"    MAE/MAD:        {m98['mae_mad']:.4f}  [95% CI: {cis['s98_mae_mad_ci'][0]:.4f}, {cis['s98_mae_mad_ci'][1]:.4f}]")
        print(f"    Pearson r:      {m98['pearson_r']:.4f}  [95% CI: {cis['s98_pr_ci'][0]:.4f}, {cis['s98_pr_ci'][1]:.4f}]")
        print(f"    Within Spearman:{m98['within_spearman']:.4f}  [95% CI: {cis['s98_sp_ci'][0]:.4f}, {cis['s98_sp_ci'][1]:.4f}] (N_ge4={m98['n_cpx_ge4']})")
        
        print(f"  Increment (Stage 98 - Stage 76):")
        print(f"    Delta Rel Error:{delta_rel:+.4f}  [95% CI: {cis['inc_rel_ci'][0]:+.4f}, {cis['inc_rel_ci'][1]:+.4f}]")
        print(f"    Delta MAE/MAD:  {delta_mae_mad:+.4f}  [95% CI: {cis['inc_mae_mad_ci'][0]:+.4f}, {cis['inc_mae_mad_ci'][1]:+.4f}]")
        print(f"    Delta Pearson r:{delta_pr:+.4f}  [95% CI: {cis['inc_pr_ci'][0]:+.4f}, {cis['inc_pr_ci'][1]:+.4f}]")
        print(f"    Delta Within Sp:{delta_sp:+.4f}  [95% CI: {cis['inc_sp_ci'][0]:+.4f}, {cis['inc_sp_ci'][1]:+.4f}]")
        
        rec = {
            "stratum": st,
            "n_mutations": n_mut,
            "n_complexes": n_cpx,
            "s76_rel_err": round(m76['rel_err'], 4),
            "s76_rel_err_ci": f"[{cis['s76_rel_ci'][0]:.4f}, {cis['s76_rel_ci'][1]:.4f}]",
            "s76_mae_mad": round(m76['mae_mad'], 4),
            "s76_mae_mad_ci": f"[{cis['s76_mae_mad_ci'][0]:.4f}, {cis['s76_mae_mad_ci'][1]:.4f}]",
            "s76_pearson_r": round(m76['pearson_r'], 4),
            "s76_pearson_r_ci": f"[{cis['s76_pr_ci'][0]:.4f}, {cis['s76_pr_ci'][1]:.4f}]",
            "s76_within_spearman": round(m76['within_spearman'], 4) if not np.isnan(m76['within_spearman']) else "N/A",
            "s76_within_spearman_ci": f"[{cis['s76_sp_ci'][0]:.4f}, {cis['s76_sp_ci'][1]:.4f}]" if not np.isnan(cis['s76_sp_ci'][0]) else "N/A",
            
            "s98_rel_err": round(m98['rel_err'], 4),
            "s98_rel_err_ci": f"[{cis['s98_rel_ci'][0]:.4f}, {cis['s98_rel_ci'][1]:.4f}]",
            "s98_mae_mad": round(m98['mae_mad'], 4),
            "s98_mae_mad_ci": f"[{cis['s98_mae_mad_ci'][0]:.4f}, {cis['s98_mae_mad_ci'][1]:.4f}]",
            "s98_pearson_r": round(m98['pearson_r'], 4),
            "s98_pearson_r_ci": f"[{cis['s98_pr_ci'][0]:.4f}, {cis['s98_pr_ci'][1]:.4f}]",
            "s98_within_spearman": round(m98['within_spearman'], 4) if not np.isnan(m98['within_spearman']) else "N/A",
            "s98_within_spearman_ci": f"[{cis['s98_sp_ci'][0]:.4f}, {cis['s98_sp_ci'][1]:.4f}]" if not np.isnan(cis['s98_sp_ci'][0]) else "N/A",
            
            "inc_rel_err": round(delta_rel, 4),
            "inc_rel_err_ci": f"[{cis['inc_rel_ci'][0]:+.4f}, {cis['inc_rel_ci'][1]:+.4f}]",
            "inc_mae_mad": round(delta_mae_mad, 4),
            "inc_mae_mad_ci": f"[{cis['inc_mae_mad_ci'][0]:+.4f}, {cis['inc_mae_mad_ci'][1]:+.4f}]",
            "inc_pearson_r": round(delta_pr, 4),
            "inc_pearson_r_ci": f"[{cis['inc_pr_ci'][0]:+.4f}, {cis['inc_pr_ci'][1]:+.4f}]",
            "inc_within_spearman": round(delta_sp, 4) if not np.isnan(delta_sp) else "N/A",
            "inc_within_spearman_ci": f"[{cis['inc_sp_ci'][0]:+.4f}, {cis['inc_sp_ci'][1]:+.4f}]" if not np.isnan(cis['inc_sp_ci'][0]) else "N/A",
            "n_complexes_ge4": m76['n_cpx_ge4']
        }
        records.append(rec)
        summary_dict[st] = rec
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage107/STAGE107_TRUE_HOMOLOGY_STRATIFICATION.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\nSaved true stratification table to {out_csv}")
    
    out_json = "results/stage107/STAGE107_STEP3_SUMMARY.json"
    with open(out_json, "w") as f:
        json.dump(summary_dict, f, indent=2)
    print(f"Saved Step 3 summary to {out_json}")
    print("=" * 80)

if __name__ == "__main__":
    main()
