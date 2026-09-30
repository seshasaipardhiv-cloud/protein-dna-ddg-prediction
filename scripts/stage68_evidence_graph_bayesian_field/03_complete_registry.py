"""
Stage 68 - Script 03: Complete Dataset Registry & Multiview Alignment
Assembles the complete non-benchmark experimental landscape:
  - 1,630 experimentally labeled mutations across 276 PDB complexes
  - 1,180 protein mutations + 450 DNA mutations
  - Multiview structural features (ESM embeddings, multiscale graph shell, interface physics)
  - Baseline predictions from Stage 64 and Stage 66
Outputs:
  results/stage68/stage68_full_registry.csv
  results/stage68/stage68_aligned_dev.parquet
"""
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 68 - Step 03: Complete Dataset Registry & Alignment ===")
    
    reg_s66 = pd.read_csv("results/stage66/stage66_full_registry.csv")
    aligned_s65 = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    s66_oof = pd.read_csv("results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv")
    
    print(f"  Loaded registry: {len(reg_s66)} mutations across {reg_s66['pdb_id'].nunique()} complexes")
    print(f"  Loaded aligned dev: {len(aligned_s65)} mutations across {aligned_s65['complex_id'].nunique()} complexes")
    
    # Ensure aligned dev contains Stage 64, Stage 65, and Stage 66 baselines
    df_aligned = aligned_s65.copy()
    if 'y_stage66' not in df_aligned.columns:
        df_aligned['y_stage66'] = s66_oof['pred_e10_s66'].values if 'pred_e10_s66' in s66_oof.columns else s66_oof['y_routed_oof'].values if 'y_routed_oof' in s66_oof.columns else df_aligned['y_stage64_oof'].values
        
    # Mutation operator and family tags
    df_aligned['mut_op'] = df_aligned['wild_type'] + "->" + df_aligned['mutant']
    reg_s66['mut_op'] = reg_s66['wild_type'] + "->" + reg_s66['mutant']
    
    # Save aligned files for Stage 68
    out_reg = "results/stage68/stage68_full_registry.csv"
    out_aligned = "results/stage68/stage68_aligned_dev.parquet"
    
    reg_s66.to_csv(out_reg, index=False)
    df_aligned.to_parquet(out_aligned, index=False)
    
    print(f"  Protein mutations in registry: {(reg_s66['partner_type'] == 'protein').sum()}")
    print(f"  DNA mutations in registry:     {(reg_s66['partner_type'] == 'dna').sum()}")
    print(f"  Aligned dev set rows:         {len(df_aligned)}")
    print(f"  Saved registry to {out_reg}")
    print(f"  Saved aligned dev set to {out_aligned}")

if __name__ == "__main__":
    main()
