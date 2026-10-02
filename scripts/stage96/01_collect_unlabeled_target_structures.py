"""
Stage 96 - Script 01: Collect & Characterize Unlabeled Target Manifold
Author: Antigravity AI
Date: October 2026

Mission:
Aggregate all 258 development complexes and 93 unseen benchmark complexes into a unified
unlabeled structural manifold database (N = 351 complexes):
1. Load structural geometry and interface composition (zero experimental target data).
2. Compute manifold coverage parameters (atom counts, interface size, contact density, composition).
3. Export:
   - results/stage96/STAGE96_TARGET_MANIFOLD.csv
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 96 - STEP 01: COLLECT UNLABELED TARGET STRUCTURES & MANIFOLD")
    print("=" * 80)
    
    dev_path = "results/stage95/STAGE95_COMPLEX_CONTEXT.parquet"
    bm_path = "results/stage95/STAGE95_COMPLEX_CONTEXT_BENCHMARK.parquet"
    
    assert os.path.exists(dev_path), f"Missing {dev_path}"
    assert os.path.exists(bm_path), f"Missing {bm_path}"
    
    df_dev = pd.read_parquet(dev_path)
    df_bm = pd.read_parquet(bm_path)
    
    df_dev["domain"] = "DEVELOPMENT"
    df_bm["domain"] = "TARGET_UNLABELED"
    
    df_unified = pd.concat([df_dev, df_bm], ignore_index=True)
    print(f"Total complexes in structural manifold: {len(df_unified)} (Dev: {len(df_dev)}, Target Unlabeled: {len(df_bm)})")
    
    # Manifold Summary
    summary = df_unified.groupby("domain")[["total_atoms", "protein_residues", "dna_residues", "interface_residues", "contact_density", "mean_interface_dist"]].mean()
    print("\n[MANIFOLD ARCHITECTURAL SUMMARY]")
    print(summary.to_string())
    
    out_csv = "results/stage96/STAGE96_TARGET_MANIFOLD.csv"
    df_unified.to_csv(out_csv, index=False)
    print(f"\nSaved target manifold database -> {out_csv} ({df_unified.shape})")
    print("=" * 80)

if __name__ == "__main__":
    main()
