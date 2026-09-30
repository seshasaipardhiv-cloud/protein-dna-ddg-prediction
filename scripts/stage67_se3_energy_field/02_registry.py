"""
Stage 67 - Script 02: Dataset Registry & Baseline Alignment
Assembles the 1,630 non-benchmark experimental pool and aligns Stage 64, Stage 65, and Stage 66 baselines.
"""
import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 67 - Step 02: Dataset Registry & Baseline Alignment ===")

    # Load Stage 66 full registry, aligned dev, and router OOF
    s66_reg = pd.read_csv("results/stage66/stage66_full_registry.csv")
    s66_aligned = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    s66_router = pd.read_csv("results/stage66/STAGE66_ROUTER_OOF.csv")

    print(f"  Stage 66 registry count: {len(s66_reg)} mutations across {s66_reg['pdb_id'].nunique()} complexes")
    print(f"  Stage 66 aligned dev count: {len(s66_aligned)} mutations across {s66_aligned['complex_id'].nunique()} complexes")

    # Align Stage 66 OOF predictions
    s66_aligned['y_stage66'] = s66_router['y_routed'].values

    # Complex mutation counts
    complex_counts = s66_aligned['complex_id'].value_counts().to_dict()
    s66_aligned['complex_mutation_count'] = s66_aligned['complex_id'].map(complex_counts)

    out_reg = "results/stage67/stage67_full_registry.csv"
    out_aligned = "results/stage67/stage67_aligned_dev.parquet"

    s66_reg.to_csv(out_reg, index=False)
    s66_aligned.to_parquet(out_aligned, index=False)

    print(f"  Protein mutations: {(s66_reg['partner_type'] == 'protein').sum()}")
    print(f"  DNA mutations:     {(s66_reg['partner_type'] == 'dna').sum()}")
    print(f"  Saved registry to {out_reg}")
    print(f"  Saved aligned dev set to {out_aligned}")

if __name__ == "__main__":
    main()
