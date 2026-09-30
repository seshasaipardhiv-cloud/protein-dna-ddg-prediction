"""
Stage 34 — Step 01: Build Comprehensive Non-Benchmark Training Pool
===================================================================
Constructs the broadest legal non-benchmark training pool:
1. training_all_mutations (1,180 protein + 450 DNA = 1,630 mutations across 258 PDBs)
2. training_protein_mutations (1,180 protein mutations, replicating PDA-MutPred scale)
3. training_dna_mutations (450 DNA mutations, SAMPDI-3D scale)
4. Assigns strict 5-fold PDB GroupKFold groupings.
5. Verifies 0 PDB overlap with the 93 benchmark complexes.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def main():
    print("=" * 80)
    print("STAGE 34 — STEP 01: BUILD TRAINING POOL")
    print("=" * 80)

    os.makedirs("data/stage34", exist_ok=True)
    os.makedirs("results/stage34", exist_ok=True)

    # 1. Load Frozen Benchmark Complexes
    df_bm = pd.read_parquet("data/stage33/gated_meta_bench.parquet")
    bm_pdbs = set(df_bm['pdb_id'].str.upper().unique())
    print(f"  ✓ Benchmark complexes: N={len(bm_pdbs)} PDBs ({len(df_bm)} mutations)")

    # 2. Load Protein Training Pool (expanded_train_pool.csv, 1180 mutations)
    df_exp = pd.read_csv("data/expanded/expanded_train_pool.csv")
    df_exp['pdb_id'] = df_exp['pdb_id'].str.upper()
    df_exp['is_dna'] = False
    df_exp['mutation_class'] = 'protein'
    df_exp['target'] = df_exp['experimental_ddg_normalized']  # Project sign convention

    # Normalize canonical key
    df_exp['canon_key'] = (
        'P_' + df_exp['pdb_id'] + '_' +
        df_exp['protein_chain'].str.upper() + '_' +
        df_exp['wild_type'].str.upper() +
        df_exp['residue_position'].astype(str) +
        df_exp['mutant'].str.upper()
    )

    # 3. Load DNA Training Pool (canonical_clean_train_pool.csv, 450 DNA mutations)
    df_uni = pd.read_csv("data/unified_2026/canonical_clean_train_pool.csv")
    df_dna = df_uni[df_uni['mutation_type'] == 'dna_single_base_pair'].copy()
    df_dna['pdb_id'] = df_dna['pdb_id'].str.upper()
    df_dna['is_dna'] = True
    df_dna['mutation_class'] = 'dna'
    df_dna['target'] = df_dna['normalized_ddg_median']  # Project sign convention
    df_dna['canon_key'] = df_dna['canonical_mutation_key']
    df_dna['wild_type'] = df_dna['wt_entity']
    df_dna['mutant'] = df_dna['mut_entity']
    df_dna['residue_position'] = df_dna['pos']
    df_dna['protein_chain'] = df_dna['chain_id']

    # 4. Filter Benchmark Overlap
    exp_leak = df_exp['pdb_id'].isin(bm_pdbs)
    dna_leak = df_dna['pdb_id'].isin(bm_pdbs)
    assert exp_leak.sum() == 0, f"Leakage detected in protein pool: {exp_leak.sum()} mutations!"
    assert dna_leak.sum() == 0, f"Leakage detected in DNA pool: {dna_leak.sum()} mutations!"
    print(f"  ✓ Zero-leakage verified: 0 PDB overlaps with benchmark")

    # Align common columns
    common_cols = [
        'canon_key', 'pdb_id', 'protein_chain', 'residue_position',
        'wild_type', 'mutant', 'is_dna', 'mutation_class', 'target'
    ]

    df_prot_clean = df_exp[common_cols].drop_duplicates(subset=['canon_key']).reset_index(drop=True)
    df_dna_clean = df_dna[common_cols].drop_duplicates(subset=['canon_key']).reset_index(drop=True)
    df_all = pd.concat([df_prot_clean, df_dna_clean], ignore_index=True)

    # 5. Assign GroupKFold Folds (PDB-grouped)
    gkf = GroupKFold(n_splits=5)
    df_all['fold'] = -1
    for fold, (_, val_idx) in enumerate(gkf.split(df_all, groups=df_all['pdb_id'])):
        df_all.loc[val_idx, 'fold'] = fold

    # Separate protein and DNA fold assignments
    df_prot_clean['fold'] = -1
    for fold, (_, val_idx) in enumerate(gkf.split(df_prot_clean, groups=df_prot_clean['pdb_id'])):
        df_prot_clean.loc[val_idx, 'fold'] = fold

    df_dna_clean['fold'] = -1
    for fold, (_, val_idx) in enumerate(gkf.split(df_dna_clean, groups=df_dna_clean['pdb_id'])):
        df_dna_clean.loc[val_idx, 'fold'] = fold

    # Save datasets
    df_all.to_parquet("data/stage34/training_all_mutations.parquet", index=False)
    df_prot_clean.to_parquet("data/stage34/training_protein_mutations.parquet", index=False)
    df_dna_clean.to_parquet("data/stage34/training_dna_mutations.parquet", index=False)

    print(f"  ✓ Saved training_all_mutations: N={len(df_all)} ({df_all['pdb_id'].nunique()} PDBs)")
    print(f"    - Protein mutations: N={len(df_prot_clean)} ({df_prot_clean['pdb_id'].nunique()} PDBs)")
    print(f"    - DNA mutations:     N={len(df_dna_clean)} ({df_dna_clean['pdb_id'].nunique()} PDBs)")
    print("\nStep 01 completed successfully.\n")


if __name__ == "__main__":
    main()
