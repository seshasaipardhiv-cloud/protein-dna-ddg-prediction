#!/usr/bin/env python3
"""
STAGE 100 - SCRIPT 01: TEACHER DATASET FIREWALL & COHORT PARTITIONING
Author: Antigravity AI
Date: October 2026

Mission:
Establish the strict Clean-Room Data Firewall for the Alchemical Free-Energy Teacher:
  1. Isolate the Development Cohort (N = 1,180 mutations across 258 complexes).
     - Attach development experimental labels (y_true), Stage 98 predictions (y_s98),
       and Stage 98 residuals (res_s98).
  2. Verify Zero Cross-Complex Leakage between Development and Benchmark:
     - 258 Development complexes vs 93 Benchmark complexes.
     - Intersection = 0 complexes.
  3. Include Benchmark Cohort (N = 976 mutations) as strictly UNLABELED structural inputs.
     - Target ddg is never loaded or accessed.
  4. Output clean partitioned master dataset:
     - results/stage100/STAGE100_TEACHER_DATASET.parquet
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 100 - SCRIPT 01: TEACHER DATASET FIREWALL & COHORT PARTITIONING")
    print("=" * 80)
    
    op_path = "results/stage99/STAGE99_THERMODYNAMIC_OPERATORS.parquet"
    oof98_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(op_path), f"Missing {op_path}"
    assert os.path.exists(oof98_path), f"Missing {oof98_path}"
    
    df_all = pd.read_parquet(op_path)
    df_oof98 = pd.read_csv(oof98_path)
    n_total = len(df_all)
    print(f"Loaded master feature matrix: {n_total} mutations.")
    
    dev_mask = (df_all["cohort"] == "DEVELOPMENT").values
    bm_mask = (df_all["cohort"] == "BENCHMARK").values
    
    df_dev = df_all.loc[dev_mask].copy().reset_index(drop=True)
    df_bm = df_all.loc[bm_mask].copy().reset_index(drop=True)
    
    assert len(df_dev) == 1180, f"Expected 1180 development mutations, got {len(df_dev)}"
    assert len(df_bm) == 976, f"Expected 976 benchmark mutations, got {len(df_bm)}"
    
    dev_complexes = set(df_dev["complex_id"].unique())
    bm_complexes = set(df_bm["complex_id"].unique())
    overlap = dev_complexes.intersection(bm_complexes)
    print(f"Development complexes: {len(dev_complexes)}")
    print(f"Benchmark complexes:   {len(bm_complexes)}")
    print(f"Complex intersection:  {len(overlap)}")
    assert len(overlap) == 0, f"Leakage violation: {overlap} complexes present in both cohorts!"
    print("Clean-Room Complex Firewall: [VERIFIED ZERO OVERLAP]")
    
    # Attach development targets (only for development cohort!)
    df_dev["y_true"] = df_oof98["y_true"].values
    df_dev["y_stage98"] = df_oof98["y_stage98"].values
    df_dev["residual_s98"] = df_oof98["residual_s98"].values
    
    # For benchmark cohort, experimental targets are set to NaN (strictly unlabeled)
    df_bm["y_true"] = np.nan
    df_bm["y_stage98"] = np.nan
    df_bm["residual_s98"] = np.nan
    
    df_teacher = pd.concat([df_dev, df_bm], ignore_index=True)
    out_path = "results/stage100/STAGE100_TEACHER_DATASET.parquet"
    df_teacher.to_parquet(out_path, index=False)
    
    print(f"\nSuccessfully created firewall-partitioned dataset: {df_teacher.shape}")
    print(f"  - Development mutations: {len(df_dev)} (LABELED)")
    print(f"  - Benchmark mutations:   {len(df_bm)} (UNLABELED)")
    print(f"Saved to {out_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
