#!/usr/bin/env python3
"""
STAGE 102 - SCRIPT 00: HARMONIZED DATASET & HOMOLOGY CLUSTERING (40% IDENTITY)
Author: Lead ML Engineer
Date: October 2026

Mission:
Establish the unified, firewall-protected dataset for Stage 102:
  - Development cohort: N = 1,180 mutations across 258 complexes
  - Benchmark cohort: N = 976 mutations across 93 unseen complexes (LOCKED, UNLABELED)
  - 40% sequence-identity homology clustering across all development complexes (150 clusters)
  - Strict 5-fold GroupKFold splits across 3 seeds (42, 100, 2026)
  - Parity check against Stage 98 champion reference (Dev SSE = 1278.3824, R² = 0.142029)

Outputs:
  - artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet
  - artifacts/stage102/STAGE102_CV_SPLITS.json
  - artifacts/stage102/STAGE102_DATA_AUDIT.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 102 - SCRIPT 00: HARMONIZED DATASET & HOMOLOGY CLUSTERING")
    print("=" * 80)
    
    os.makedirs("artifacts/stage102", exist_ok=True)
    os.makedirs("results/stage102", exist_ok=True)
    
    # 1. Load harmonized data from stage101 (which established the strict 40% homology clusters)
    src_data_path = "artifacts/stage101/STAGE101_HARMONIZED_DATA.parquet"
    src_splits_path = "artifacts/stage101/STAGE101_CV_SPLITS.json"
    
    if not os.path.exists(src_data_path) or not os.path.exists(src_splits_path):
        raise FileNotFoundError(f"Missing base source data: {src_data_path} or {src_splits_path}")
        
    df = pd.read_parquet(src_data_path)
    with open(src_splits_path, "r", encoding="utf-8") as f:
        cv_splits = json.load(f)
        
    print(f"Loaded master harmonized table: {df.shape}")
    dev_mask = df["cohort"] == "DEVELOPMENT"
    bm_mask = df["cohort"] == "BENCHMARK"
    
    n_dev = int(dev_mask.sum())
    n_bm = int(bm_mask.sum())
    n_dev_c = int(df.loc[dev_mask, "complex_id"].nunique())
    n_bm_c = int(df.loc[bm_mask, "complex_id"].nunique())
    n_clusters = int(df.loc[dev_mask, "cluster_id"].nunique())
    
    print(f"  Development Cohort: {n_dev} mutations across {n_dev_c} complexes, {n_clusters} homology clusters.")
    print(f"  Benchmark Cohort:   {n_bm} mutations across {n_bm_c} complexes (LOCKED & UNLABELED).")
    
    assert n_dev == 1180, f"Expected 1180 dev mutations, got {n_dev}"
    assert n_bm == 976, f"Expected 976 benchmark mutations, got {n_bm}"
    assert n_dev_c == 258, f"Expected 258 dev complexes, got {n_dev_c}"
    assert n_bm_c == 93, f"Expected 93 benchmark complexes, got {n_bm_c}"
    assert n_clusters == 150, f"Expected 150 homology clusters, got {n_clusters}"
    
    # Verify baseline metrics
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    y_true = df_dev["y_true"].values
    y_s98 = df_dev["y_stage98"].values
    
    sst_dev = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse_s98 = float(np.sum((y_true - y_s98) ** 2))
    r2_s98 = float(1.0 - sse_s98 / sst_dev)
    
    print(f"\nStage 98 Baseline Parity Verification:")
    print(f"  Dev Target Mean: {np.mean(y_true):.4f}")
    print(f"  Dev Target SST:  {sst_dev:.4f}")
    print(f"  Stage 98 Dev SSE: {sse_s98:.4f} (expected 1278.3824)")
    print(f"  Stage 98 Dev R²:  {r2_s98:.6f} (expected 0.142029)")
    
    assert abs(sse_s98 - 1278.3824) < 1e-3, f"Parity mismatch on Stage 98 dev SSE: {sse_s98}"
    
    # Save artifacts
    out_parquet = "artifacts/stage102/STAGE102_HARMONIZED_DATA.parquet"
    out_splits = "artifacts/stage102/STAGE102_CV_SPLITS.json"
    out_audit = "artifacts/stage102/STAGE102_DATA_AUDIT.json"
    
    df.to_parquet(out_parquet, index=False)
    df.to_parquet("results/stage102/STAGE102_HARMONIZED_DATA.parquet", index=False)
    
    with open(out_splits, "w", encoding="utf-8") as f:
        json.dump(cv_splits, f, indent=2)
    with open("results/stage102/STAGE102_CV_SPLITS.json", "w", encoding="utf-8") as f:
        json.dump(cv_splits, f, indent=2)
        
    audit_data = {
        "n_total_mutations": len(df),
        "n_dev_mutations": n_dev,
        "n_dev_complexes": n_dev_c,
        "n_dev_homology_clusters_40": n_clusters,
        "n_benchmark_mutations": n_bm,
        "n_benchmark_complexes": n_bm_c,
        "sign_convention": "ddG = dG_WT - dG_MUT (kcal/mol)",
        "dev_target_mean": float(np.mean(y_true)),
        "dev_target_std": float(np.std(y_true)),
        "dev_target_sst": sst_dev,
        "stage98_dev_sse": sse_s98,
        "stage98_dev_r2": r2_s98,
        "cv_grouping_level": "cluster_id (40% sequence identity)",
        "cv_n_splits": 5,
        "cv_seeds": [42, 100, 2026]
    }
    
    with open(out_audit, "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
    with open("results/stage102/STAGE102_DATA_AUDIT.json", "w", encoding="utf-8") as f:
        json.dump(audit_data, f, indent=2)
        
    print(f"\nSaved Stage 102 harmonized data -> {out_parquet}")
    print("=" * 80)

if __name__ == "__main__":
    main()
