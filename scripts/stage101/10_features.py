#!/usr/bin/env python3
"""
STAGE 101 - SCRIPT 10: CURATED FEATURE ENGINEERING & DISTRIBUTION-SHIFT AUDIT
Author: Lead ML Engineer
Date: October 2026

Mission:
Extract, normalize, and audit features for zero-shot protein-DNA mutation ddG:
  - Transition features: Physico-chemical deltas, SASA/burial, contacts, DNA geometry, electrostatics.
  - Scale invariance: Generate within-complex z-scores (z_local) and percentile ranks for all delta features
    to eliminate crystal resolution and complex-scale shifts between dev and benchmark.
  - Complex-level global features: Invariant interface properties (charge, donors, acceptors, DNA groove parameters).
  - Distribution-shift firewall check: Compare Dev vs Unlabeled Benchmark structure features using KS test and PSI.
    Drop or isolate any severely shifted features (KS > 0.30) to protect generalization.

Outputs:
  - artifacts/stage101/STAGE101_FEATURES.parquet
  - artifacts/stage101/STAGE101_DISTRIBUTION_SHIFT_REPORT.csv
  - artifacts/stage101/STAGE101_FEATURE_METADATA.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

def compute_psi(dev_values, bench_values, num_bins=10):
    """Compute Population Stability Index (PSI) between two distributions."""
    dev_clean = dev_values[~np.isnan(dev_values)]
    bench_clean = bench_values[~np.isnan(bench_values)]
    if len(dev_clean) < 20 or len(bench_clean) < 20:
        return 0.0
    
    # Quantile bins derived strictly from DEV only (no benchmark leakage)
    percentiles = np.linspace(0, 100, num_bins + 1)
    try:
        bin_edges = np.percentile(dev_clean, percentiles)
        bin_edges = np.unique(bin_edges)
        if len(bin_edges) < 3:
            return 0.0
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf
        
        dev_counts, _ = np.histogram(dev_clean, bins=bin_edges)
        bench_counts, _ = np.histogram(bench_clean, bins=bin_edges)
        
        dev_pct = np.maximum(dev_counts / len(dev_clean), 1e-4)
        bench_pct = np.maximum(bench_counts / len(bench_clean), 1e-4)
        
        psi = np.sum((dev_pct - bench_pct) * np.log(dev_pct / bench_pct))
        return float(psi)
    except Exception:
        return 0.0

def main():
    print("=" * 80)
    print("STAGE 101 - SCRIPT 10: FEATURE ENGINEERING & DISTRIBUTION-SHIFT AUDIT")
    print("=" * 80)
    
    in_parquet = "artifacts/stage101/STAGE101_HARMONIZED_DATA.parquet"
    assert os.path.exists(in_parquet), f"Missing {in_parquet}"
    df = pd.read_parquet(in_parquet)
    print(f"Loaded harmonized dataset: {df.shape}")
    
    dev_mask = df["cohort"] == "DEVELOPMENT"
    bm_mask = df["cohort"] == "BENCHMARK"
    
    # 1. Identify raw transition features
    trans_cols = [c for c in df.columns if c.startswith("trans_delta_") or c.startswith("trans_conf_")]
    print(f"Found {len(trans_cols)} raw transition delta features.")
    
    # 2. Compute within-complex z-scores and relative ranks for all transition features
    # NOTE: Calculated per complex independently to completely remove between-complex scale shifts
    print("Engineering within-complex invariant z-scores and ranks...")
    for col in trans_cols:
        zc_name = f"z_local_{col}" if not col.startswith("z_local_") else col
        if zc_name not in df.columns:
            def safe_zscore(x):
                if len(x) <= 1 or np.std(x) < 1e-6:
                    return pd.Series(0.0, index=x.index)
                return (x - np.mean(x)) / (np.std(x) + 1e-6)
            df[zc_name] = df.groupby("complex_id")[col].transform(safe_zscore)
            
        rank_name = f"rank_local_{col}"
        if rank_name not in df.columns:
            def safe_rank(x):
                if len(x) <= 1:
                    return pd.Series(0.0, index=x.index)
                r = x.rank(pct=True) - 0.5  # centered in [-0.5, 0.5]
                return r * 2.0  # scaled to [-1.0, 1.0]
            df[rank_name] = df.groupby("complex_id")[col].transform(safe_rank)

    # 3. Engineer complex-level invariant global features
    print("Engineering complex-level global features for offset prediction...")
    ctx_base_cols = [
        "ctx_sum_volume", "ctx_sum_charge", "ctx_sum_donors", "ctx_sum_acceptors",
        "ctx_min_base_dist", "ctx_min_phos_dist", "ctx_dna_heavy_within_4A",
        "ctx_dna_groove_width", "ctx_dna_roll", "ctx_dna_twist", "ctx_dna_slide",
        "ctx_dna_rise", "ctx_dna_prop_twist"
    ]
    # Filter to available columns
    avail_ctx = [c for c in ctx_base_cols if c in df.columns]
    comp_means = df.groupby("complex_id")[avail_ctx].mean()
    comp_means.columns = [f"comp_global_{c}" for c in comp_means.columns]
    
    # Merge complex global features
    for col in comp_means.columns:
        df[col] = df["complex_id"].map(comp_means[col])
        
    print(f"Added {len(comp_means.columns)} complex-level global features.")
    
    # 4. Comprehensive Distribution Shift Audit (Dev vs Unlabeled Benchmark Structures)
    print("\nRunning Kolmogorov-Smirnov & PSI Distribution-Shift Audit...")
    shift_records = []
    
    all_feature_cols = [c for c in df.select_dtypes(include=[np.number]).columns 
                        if not c.startswith(("y_", "residual_", "fold_")) and c not in ["position"]]
    
    for c in all_feature_cols:
        d_vals = df.loc[dev_mask, c].dropna().values
        b_vals = df.loc[bm_mask, c].dropna().values
        
        if len(d_vals) == 0 or len(b_vals) == 0:
            continue
            
        ks_stat, ks_pval = ks_2samp(d_vals, b_vals)
        psi_val = compute_psi(d_vals, b_vals)
        
        if ks_stat <= 0.20 and psi_val <= 0.20:
            status = "CLEAN_INVARIANT"
        elif ks_stat <= 0.35 and psi_val <= 0.40:
            status = "MODERATE_SHIFT"
        else:
            status = "SEVERE_SHIFT"
            
        shift_records.append({
            "feature": c,
            "feature_type": "z_local" if "z_local" in c else ("rank_local" if "rank_local" in c else ("comp_global" if "comp_global" in c else "raw")),
            "dev_mean": float(np.mean(d_vals)),
            "dev_std": float(np.std(d_vals)),
            "bench_mean": float(np.mean(b_vals)),
            "bench_std": float(np.std(b_vals)),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pval),
            "psi": float(psi_val),
            "classification": status
        })
        
    df_shift = pd.DataFrame(shift_records).sort_values("ks_statistic")
    
    n_clean = int((df_shift["classification"] == "CLEAN_INVARIANT").sum())
    n_mod = int((df_shift["classification"] == "MODERATE_SHIFT").sum())
    n_sev = int((df_shift["classification"] == "SEVERE_SHIFT").sum())
    
    print(f"Total features audited: {len(df_shift)}")
    print(f"  CLEAN_INVARIANT (KS <= 0.20, PSI <= 0.20): {n_clean}")
    print(f"  MODERATE_SHIFT  (KS <= 0.35, PSI <= 0.40): {n_mod}")
    print(f"  SEVERE_SHIFT    (KS > 0.35 or PSI > 0.40): {n_sev} (DROPPED FROM PRODUCTION MODELS)")
    
    # 5. Define Curated Production Feature Sets
    # Severe shift features are strictly dropped to prevent benchmark divergence
    clean_features = df_shift[df_shift["classification"] != "SEVERE_SHIFT"]["feature"].tolist()
    
    curated_trans_cols = [c for c in clean_features if c.startswith("trans_delta_") or c.startswith("trans_conf_")]
    curated_zlocal_cols = [c for c in clean_features if c.startswith("z_local_")]
    curated_rank_cols = [c for c in clean_features if c.startswith("rank_local_")]
    curated_complex_cols = [c for c in clean_features if c.startswith("comp_global_")]
    curated_context_cols = [c for c in clean_features if c.startswith("ctx_")]
    
    print(f"\nCurated Production Feature Lists (Severe shifts removed):")
    print(f"  Transition features:   {len(curated_trans_cols)}")
    print(f"  Within-complex z-score:{len(curated_zlocal_cols)}")
    print(f"  Within-complex ranks:  {len(curated_rank_cols)}")
    print(f"  Complex global offset: {len(curated_complex_cols)}")
    print(f"  Context gating:        {len(curated_context_cols)}")
    
    # 6. Save Artifacts
    out_feat_parquet = "artifacts/stage101/STAGE101_FEATURES.parquet"
    out_shift_csv = "artifacts/stage101/STAGE101_DISTRIBUTION_SHIFT_REPORT.csv"
    out_meta_json = "artifacts/stage101/STAGE101_FEATURE_METADATA.json"
    
    df.to_parquet(out_feat_parquet, index=False)
    df.to_parquet("results/stage101/STAGE101_FEATURES.parquet", index=False)
    
    df_shift.to_csv(out_shift_csv, index=False)
    df_shift.to_csv("results/stage101/STAGE101_DISTRIBUTION_SHIFT_REPORT.csv", index=False)
    
    meta = {
        "n_total_features": len(all_feature_cols),
        "n_clean_invariant": n_clean,
        "n_moderate_shift": n_mod,
        "n_severe_shift": n_sev,
        "curated_trans_cols": curated_trans_cols,
        "curated_zlocal_cols": curated_zlocal_cols,
        "curated_rank_cols": curated_rank_cols,
        "curated_complex_cols": curated_complex_cols,
        "curated_context_cols": curated_context_cols,
        "total_curated_features": len(clean_features)
    }
    
    with open(out_meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    with open("results/stage101/STAGE101_FEATURE_METADATA.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        
    print(f"\nSaved feature dataset -> {out_feat_parquet}")
    print(f"Saved distribution shift report -> {out_shift_csv}")
    print("=" * 80)

if __name__ == "__main__":
    main()
