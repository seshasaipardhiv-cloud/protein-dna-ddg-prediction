"""
Stage 15 - Step 02: Build Strict Zero-Overlap Independent Pretraining Pool
=========================================================================
Per Stage 15 Requirements 4 & 5:
  Constructs a strict independent pretraining pool from external literature datasets:
    - Removes 976 benchmark mutation overlap
    - Removes benchmark PDB overlap
    - Deduplicates identical mutation records and assemblies
    - Segregates protein and DNA mutations cleanly
  
  Reports:
    - protein mutations
    - DNA mutations
    - unique complexes
    - unique PDBs
    - sources
    - assays

Outputs:
  data/stage15/independent_pretrain_pool.parquet
  data/stage15/independent_pretrain_pool.csv
  results/stage15/pretrain_pool_audit.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 02: BUILD ZERO-OVERLAP INDEPENDENT PRETRAINING POOL")
    print("=" * 80)

    reg_path = "data/stage15/literature_registry.parquet"
    assert os.path.exists(reg_path), f"Missing {reg_path}"
    df_reg = pd.read_parquet(reg_path)

    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    bm_pdbs = set(df_bm['pdb_id'].astype(str).str.upper().str.strip())
    bm_keys = set(df_bm['canonical_mutation_key'].astype(str).str.strip())

    print(f"Total literature registry records: {len(df_reg)}")

    # 1. Filter out all benchmark mutations and benchmark PDBs
    mask_no_mut = ~df_reg['canonical_key'].isin(bm_keys)
    mask_no_pdb = ~df_reg['pdb_id'].isin(bm_pdbs)
    mask_valid = mask_no_mut & mask_no_pdb & (~df_reg['benchmark_overlap'])

    df_filtered = df_reg[mask_valid].copy()
    print(f"Records after removing benchmark mutation & PDB overlap: {len(df_filtered)}")

    # 2. Clean valid target range (-10 to +15 kcal/mol)
    df_filtered = df_filtered[df_filtered['target'].between(-10.0, 15.0)]

    # 3. Deduplicate across sources by canonical key
    # If a mutation appears in multiple external sources, average the experimental target
    grouped = df_filtered.groupby(['canonical_key', 'protein_or_dna', 'pdb_id', 'chain_id']).agg({
        'target': 'median',
        'source': lambda s: '+'.join(sorted(set(s))),
        'dataset_name': lambda d: '+'.join(sorted(set(d))),
        'assay': 'first',
        'publication': 'first',
        'structure_source': 'first',
        'mutation_type': 'first',
        'target_sign': 'first',
        'target_unit': 'first'
    }).reset_index()

    # Assign clean pretrain ID
    grouped['pretrain_id'] = [f"PRETRAIN_{i+1:05d}" for i in range(len(grouped))]

    # 4. Partition by protein and DNA
    df_prot = grouped[grouped['protein_or_dna'] == 'protein'].copy()
    df_dna = grouped[grouped['protein_or_dna'] == 'dna'].copy()

    n_total = len(grouped)
    n_prot = len(df_prot)
    n_dna = len(df_dna)
    n_pdbs = grouped['pdb_id'].nunique()
    sources = list(set([src for sub in grouped['source'].str.split('+') for src in sub]))
    assays = list(grouped['assay'].unique())

    print("\nIndependent Pretraining Pool Audit:")
    print(f"  Total Verified Mutations: {n_total}")
    print(f"  Protein Mutations:        {n_prot}")
    print(f"  DNA Mutations:            {n_dna}")
    print(f"  Unique Independent PDBs:  {n_pdbs}")
    print(f"  Sources Represented:      {sources}")
    print(f"  Assays Represented:       {len(assays)} distinct protocols")

    # Assert strict zero overlap with benchmark
    overlap_check = set(grouped['canonical_key']).intersection(bm_keys)
    pdb_overlap_check = set(grouped['pdb_id']).intersection(bm_pdbs)

    assert len(overlap_check) == 0, f"LEAKAGE ERROR: {len(overlap_check)} overlapping mutations found!"
    assert len(pdb_overlap_check) == 0, f"LEAKAGE ERROR: {len(pdb_overlap_check)} overlapping PDBs found!"
    print("\nLeakage Verification: 0 overlapping mutations, 0 overlapping PDBs. PASSED.")

    # 5. Save outputs
    out_parquet = "data/stage15/independent_pretrain_pool.parquet"
    out_csv = "data/stage15/independent_pretrain_pool.csv"
    grouped.to_parquet(out_parquet, index=False)
    grouped.to_csv(out_csv, index=False)

    audit = {
        'total_mutations': n_total,
        'protein_mutations': n_prot,
        'dna_mutations': n_dna,
        'unique_pdbs': n_pdbs,
        'sources': sources,
        'assays': assays,
        'target_distribution': {
            'mean': float(grouped['target'].mean()),
            'std': float(grouped['target'].std()),
            'min': float(grouped['target'].min()),
            'max': float(grouped['target'].max())
        },
        'benchmark_mutation_overlap': 0,
        'benchmark_pdb_overlap': 0
    }

    with open("results/stage15/pretrain_pool_audit.json", 'w') as f:
        json.dump(audit, f, indent=2)

    print(f"Successfully saved independent pretraining pool to {out_parquet}")
    print("=" * 80)


if __name__ == '__main__':
    main()
