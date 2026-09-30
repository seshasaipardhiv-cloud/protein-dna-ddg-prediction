"""
Stage 70 - Script 05: Nonbenchmark Experimental Registry & Baseline Alignment
Registers the full 1,630 experimental nonbenchmark mutation pool:
  - 1,180 protein mutations across 258 complexes
  - 450 DNA mutations across 18 complexes
  - Aligns Stage 64, 65, 66 predictions for comparison
Outputs:
  results/stage70/stage70_full_registry.csv
  results/stage70/stage70_aligned_dev.parquet
"""
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 70 - Step 05: Dataset Registry & Baseline Alignment ===")
    
    s69_reg = pd.read_csv("results/stage69/stage69_full_registry.csv")
    s69_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    s66_oof = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    
    df_aligned = s69_dev.copy()
    if 'y_stage66' not in df_aligned.columns:
        df_aligned['y_stage66'] = s66_oof['pred_e10_s66'].values
        
    out_reg = "results/stage70/stage70_full_registry.csv"
    out_aligned = "results/stage70/stage70_aligned_dev.parquet"
    
    s69_reg.to_csv(out_reg, index=False)
    df_aligned.to_parquet(out_aligned, index=False)
    
    print(f"  Registry: {len(s69_reg)} mutations across {s69_reg['pdb_id'].nunique()} complexes")
    print(f"  Aligned Dev: {len(df_aligned)} mutations across {df_aligned['complex_id'].nunique()} complexes")
    print(f"  Saved {out_reg} and {out_aligned}")

if __name__ == "__main__":
    main()
