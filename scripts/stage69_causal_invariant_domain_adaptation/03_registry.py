"""
Stage 69 - Script 03: Full Nonbenchmark Dataset Registry & Multiview Alignment
Registers the full 1,630 experimental nonbenchmark mutation pool:
  - 1,180 protein mutations across 258 complexes
  - 450 DNA mutations across 18 complexes
  - Aligns Stage 64, Stage 65, and Stage 66 baselines
Outputs:
  results/stage69/stage69_full_registry.csv
  results/stage69/stage69_aligned_dev.parquet
"""
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 69 - Step 03: Dataset Registry & Baseline Alignment ===")
    
    s68_reg = pd.read_csv("results/stage68/stage68_full_registry.csv")
    s68_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    s66_oof = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    
    df_aligned = s68_dev.copy()
    if 'y_stage66' not in df_aligned.columns:
        df_aligned['y_stage66'] = s66_oof['pred_e10_s66'].values
        
    out_reg = "results/stage69/stage69_full_registry.csv"
    out_aligned = "results/stage69/stage69_aligned_dev.parquet"
    
    s68_reg.to_csv(out_reg, index=False)
    df_aligned.to_parquet(out_aligned, index=False)
    
    print(f"  Registry: {len(s68_reg)} mutations across {s68_reg['pdb_id'].nunique()} complexes")
    print(f"  Aligned Dev: {len(df_aligned)} mutations across {df_aligned['complex_id'].nunique()} complexes")
    print(f"  Saved to {out_reg} and {out_aligned}")

if __name__ == "__main__":
    main()
