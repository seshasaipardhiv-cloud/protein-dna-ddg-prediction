"""
Stage 78 - Script 00 (Setup): Benchmark Security Lockbox Initialization
Authorized setup script that seals protected benchmark labels in a secured directory.
This script is completely separated from all development scripts (01 to 11).
Generates:
  data/stage78_secure_benchmark_labels/benchmark_labels.parquet
"""
import os
import pandas as pd

def main():
    print("=== Stage 78: Initializing Benchmark Security Lockbox ===")
    secure_dir = "data/stage78_secure_benchmark_labels"
    os.makedirs(secure_dir, exist_ok=True)
    
    df_s76 = pd.read_csv("results/stage76/STAGE76_PREDICTIONS.csv")
    raw_bench = pd.read_parquet("results/stage77/stage77_state_delta_bench.parquet")
    
    df_bench_labels = pd.DataFrame({
        'entry_idx': raw_bench['entry_idx'].values,
        'complex_id': raw_bench['complex_id'].values,
        'wild_type': raw_bench['wild_type'].values,
        'mutant': raw_bench['mutant'].values,
        'y_true': df_s76['y_true'].values,
        'y_stage76_baseline': raw_bench['y_stage76_baseline'].values
    })
    
    out_labels = os.path.join(secure_dir, "benchmark_labels.parquet")
    df_bench_labels.to_parquet(out_labels, index=False)
    print(f"  SEALED: {out_labels} ({df_bench_labels.shape})")
    print(f"  Verified 0 nulls in y_true: {(df_bench_labels['y_true'].isnull().sum() == 0)}")

if __name__ == "__main__":
    main()
