"""
Stage 71 - Script 03: Unified Data & Complex Registry
Builds and verifies the full complex and mutation registry for Stage 71:
  - Development Pool: N = 1180 mutations across complete non-benchmark PDB complexes.
  - Benchmark Pool: N = 976 mutations across 93 completely unseen PDB complexes.
  - Zero Complex Overlap Audit: Asserts disjoint sets between dev and test complexes.
Outputs:
  results/stage71/stage71_full_registry.csv
"""
import os
import pandas as pd

def main():
    print("=== Stage 71 - Step 03: Unified Data & Complex Registry ===")
    os.makedirs("results/stage71", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_bm = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    
    dev_complexes = set(df_dev['complex_id'].dropna().str.upper().unique())
    bm_complexes = set(df_bm['complex_id'].dropna().str.upper().unique())
    
    overlap = dev_complexes.intersection(bm_complexes)
    assert len(overlap) == 0, f"FATAL LEAKAGE: Complex overlap detected between dev and bench: {overlap}"
    
    print(f"  Dev mutations: {len(df_dev)} across {len(dev_complexes)} complexes")
    print(f"  Bench mutations: {len(df_bm)} across {len(bm_complexes)} complexes")
    print("  Zero-overlap verification: PASSED (Disjoint complex sets guaranteed)")
    
    # Create combined registry dataframe
    dev_reg = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'].str.upper(),
        "wild_type": df_dev['wild_type'],
        "mutant": df_dev['mutant'],
        "split": "development",
        "y_true": df_dev['y_true'],
        "y_stage66": df_dev['y_stage66']
    })
    
    bm_reg = pd.DataFrame({
        "mutation_id": [f"bench_{i}" for i in range(len(df_bm))],
        "complex_id": df_bm['complex_id'].str.upper(),
        "wild_type": df_bm['wild_type'],
        "mutant": df_bm['mutant'],
        "split": "benchmark",
        "y_true": df_bm['y_true'],
        "y_stage66": df_bm['y_stage66']
    })
    
    full_reg = pd.concat([dev_reg, bm_reg], ignore_index=True)
    out_file = "results/stage71/stage71_full_registry.csv"
    full_reg.to_csv(out_file, index=False)
    print(f"  Saved unified registry: {out_file}")

if __name__ == "__main__":
    main()
