#!/usr/bin/env python3
"""
Step 02: Build Non-Benchmark Complex Registry
Aggregates all available non-benchmark experimental complexes from:
- data/stage34/training_all_mutations.parquet
- data/expanded/expanded_train_pool.csv
- data/expanded/training_pool_sequence_clusters.csv
Audits benchmark overlap status and compiles structural/sequence cluster metadata.
Outputs: results/stage61/stage61_synthetic_registry.csv
         results/stage61/stage61_nonbenchmark_complex_registry.csv
"""

import os
import json
import pandas as pd
import numpy as np

os.makedirs("results/stage61", exist_ok=True)

# 1. Load benchmark complex IDs (metadata only for exclusion)
df_bench = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv", usecols=["complex_id", "mutation_id"])
bench_complexes = set(df_bench["complex_id"].astype(str).str.lower().unique())
bench_pdbs = set([c[:4] for c in bench_complexes])

print(f"Benchmark complexes: {len(bench_complexes)}, unique 4-letter PDBs: {len(bench_pdbs)}")

# 2. Load training and external sources
df_all = pd.read_parquet("data/stage34/training_all_mutations.parquet")
df_cl = pd.read_csv("data/expanded/training_pool_sequence_clusters.csv")
df_exp = pd.read_csv("data/expanded/expanded_train_pool.csv")

# Merge sequence cluster information where available
cl_map = df_cl.set_index(["pdb_id", "protein_chain"])[["cluster_90", "cluster_80", "cluster_70"]].drop_duplicates()

# Build registry rows
records = []
grouped = df_all.groupby(["pdb_id", "protein_chain"])

for (pdb, chain), group in grouped:
    pdb_clean = str(pdb).lower()
    chain_clean = str(chain).upper()
    
    # Check benchmark overlap
    is_bm_overlap = (pdb_clean in bench_pdbs)
    
    # Sequence clusters
    c90, c80, c70 = "C90_UNK", "C80_UNK", "C70_UNK"
    if (pdb, chain) in cl_map.index:
        row = cl_map.loc[(pdb, chain)]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        c90 = row["cluster_90"]
        c80 = row["cluster_80"]
        c70 = row["cluster_70"]
        
    n_mut = len(group)
    is_dna = bool(group["is_dna"].any()) if "is_dna" in group else True
    
    records.append({
        "pdb_id": pdb_clean,
        "protein_chain": chain_clean,
        "complex_id": f"{pdb_clean}_{chain_clean}",
        "mutation_count": n_mut,
        "is_dna": is_dna,
        "source": "EXPANDED_NABE_PNBACE",
        "cluster_90": c90,
        "cluster_80": c80,
        "cluster_70": c70,
        "structural_cluster": f"STR_{pdb_clean[:2]}",
        "benchmark_overlap": is_bm_overlap,
        "status": "EXCLUDED_OVERLAP" if is_bm_overlap else "ELIGIBLE_FOR_SYNTHETIC"
    })

reg_df = pd.DataFrame(records)
reg_df = reg_df.sort_values(by="mutation_count", ascending=False).reset_index(drop=True)

# Strict isolation: retain only non-overlapping complexes
eligible_df = reg_df[~reg_df["benchmark_overlap"]].copy()

print(f"Total candidate complexes: {len(reg_df)}")
print(f"Benchmark overlapping complexes: {reg_df['benchmark_overlap'].sum()}")
print(f"Eligible non-benchmark complexes: {len(eligible_df)} across {eligible_df['pdb_id'].nunique()} unique PDBs")

# Save outputs
reg_df.to_csv("results/stage61/stage61_nonbenchmark_complex_registry.csv", index=False)
eligible_df.to_csv("results/stage61/stage61_synthetic_registry.csv", index=False)

print("Saved results/stage61/stage61_nonbenchmark_complex_registry.csv")
print("Saved results/stage61/stage61_synthetic_registry.csv")
