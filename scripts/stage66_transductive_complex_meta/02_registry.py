"""
Stage 66 - Script 02: Dataset Registry & Baseline Alignment
Assembles the 1,630 non-benchmark experimental pool and aligns Stage 64 / Stage 65 baselines.
"""
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 66 - Step 02: Dataset Registry & Baseline Alignment ===")

    # Load Stage 65 full registry and aligned dev
    s65_reg = pd.read_csv("results/stage65/stage65_full_registry.csv")
    s65_aligned = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    s65_defer = pd.read_csv("results/stage65/stage65_defer_policy.csv")

    print(f"  Stage 65 full registry mutations: {len(s65_reg)} across {s65_reg['pdb_id'].nunique()} complexes")
    print(f"  Stage 65 aligned dev mutations:   {len(s65_aligned)} across {s65_aligned['complex_id'].nunique()} complexes")

    # Add Stage 65 OOF prediction to aligned dev
    s65_aligned['y_stage64'] = s65_defer['y_stage64'].values
    s65_aligned['y_stage65'] = s65_defer['y_final_oof'].values

    # Complex mutation count (context size n_j)
    complex_counts = s65_aligned['complex_id'].value_counts().to_dict()
    s65_aligned['complex_mutation_count'] = s65_aligned['complex_id'].map(complex_counts)

    # Calculate complex-level diversity and composition
    reg_counts = s65_reg['pdb_id'].value_counts().to_dict()
    s65_reg['complex_mutation_count'] = s65_reg['pdb_id'].map(reg_counts)

    out_reg = "results/stage66/stage66_full_registry.csv"
    out_aligned = "results/stage66/stage66_aligned_dev.parquet"

    s65_reg.to_csv(out_reg, index=False)
    s65_aligned.to_parquet(out_aligned, index=False)

    print(f"  Protein mutations: {(s65_reg['partner_type'] == 'protein').sum()}")
    print(f"  DNA mutations:     {(s65_reg['partner_type'] == 'dna').sum()}")
    print(f"  Saved registry to {out_reg}")
    print(f"  Saved aligned dev set to {out_aligned}")

if __name__ == "__main__":
    main()
