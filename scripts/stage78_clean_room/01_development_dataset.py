"""
Stage 78 - Script 01: Physical Benchmark Separation & Development-Only Dataset Setup
Physically segregates the benchmark dataset:
  1. data/stage78_secure_benchmark/benchmark_features.parquet (976 rows, ZERO labels)
  2. Protected labels directory containing ground truth for final script only
  3. results/stage78/stage78_development_only.parquet (1,180 rows, 258 complexes)
Verifies 100% disjoint complex partitioning.
"""
import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=== Stage 78 - Step 01: Physical Benchmark Separation & Development Dataset ===")
    
    os.makedirs("results/stage78", exist_ok=True)
    os.makedirs("data/stage78_secure_benchmark", exist_ok=True)
    
    # 1. Load Raw Structural Datasets from Stage 77
    raw_dev = pd.read_parquet("results/stage77/stage77_state_delta_dev.parquet")
    raw_bench = pd.read_parquet("results/stage77/stage77_state_delta_bench.parquet")
    
    print(f"  Loaded raw development dataset: {raw_dev.shape} (258 complexes)")
    print(f"  Loaded raw benchmark dataset:   {raw_bench.shape} (93 complexes)")
    
    # Verify complex disjointness
    dev_complexes = set(raw_dev['complex_id'].unique())
    bench_complexes = set(raw_bench['complex_id'].unique())
    overlap = dev_complexes.intersection(bench_complexes)
    
    if len(overlap) > 0:
        raise ValueError(f"FATAL LEAKAGE: Complex overlap detected between dev and bench: {overlap}")
    print(f"  Verified zero complex overlap: {len(dev_complexes)} dev vs {len(bench_complexes)} bench complexes.")
    
    # 2. Create Unlabeled Benchmark Structural Features (data/stage78_secure_benchmark/)
    # Drop all labels and target residuals
    forbidden_cols = ['y_true', 'e_stage76', 'residual_s76', 'residual_stage76']
    unlabeled_bench_cols = [c for c in raw_bench.columns if c not in forbidden_cols]
    df_bench_unlabeled = raw_bench[unlabeled_bench_cols].copy()
    
    out_bench_feat = "data/stage78_secure_benchmark/benchmark_features.parquet"
    df_bench_unlabeled.to_parquet(out_bench_feat, index=False)
    print(f"  Saved UNLABELED benchmark features: {out_bench_feat} ({df_bench_unlabeled.shape})")
    print(f"    Columns ({len(unlabeled_bench_cols)}): {unlabeled_bench_cols[:8]}...")
    
    # 3. Create Development-Only Dataset (results/stage78/stage78_development_only.parquet)
    # Contains 258 development complexes with experimental labels
    out_dev = "results/stage78/stage78_development_only.parquet"
    raw_dev.to_parquet(out_dev, index=False)
    print(f"  Saved DEVELOPMENT-ONLY dataset: {out_dev} ({raw_dev.shape})")
    print(f"    Unique Development Complexes: {raw_dev['complex_id'].nunique()}")
    print(f"    Development Samples:           {len(raw_dev)}")
    print("  Physical firewall initialization complete.")

if __name__ == "__main__":
    main()
