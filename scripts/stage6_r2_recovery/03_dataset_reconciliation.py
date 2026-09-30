"""
Stage 6 - Step 4: Truly New Data Pool Reconciliation
====================================================
Reconciles inherited Gold training pool with genuinely new experimental observations,
producing canonical Stage 6 training pools:
  1. new_independent_protein_mutations.parquet
  2. new_independent_dna_mutations.parquet
  3. new_independent_interactions.parquet
  4. stage6_train_pool.parquet

Outputs:
  data/unified_2026/stage6/new_independent_protein_mutations.parquet
  data/unified_2026/stage6/new_independent_dna_mutations.parquet
  data/unified_2026/stage6/new_independent_interactions.parquet
  data/unified_2026/stage6/stage6_train_pool.parquet
  results/stage6_r2_recovery/dataset_expansion_report.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 4: TRULY NEW DATA POOL RECONCILIATION")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 1. Benchmark PDBs to quarantine
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    bm_pdbs = set(df_bm['pdb_id'].str.upper())

    # 2. Inherited Base Pool (Stage 5 / Stage 1.1)
    base_pool_path = "data/unified_2026/stage5/stage5_train_pool.parquet"
    df_base = pd.read_parquet(base_pool_path)
    print(f"Inherited Clean Training Pool: {len(df_base)} mutations across {df_base['pdb_id'].nunique()} complexes.")

    # 3. Newly Ingested Sources (NABE, DeepPNI)
    new_src_path = os.path.join(data_dir, "ingested_new_sources.parquet")
    df_new = pd.read_parquet(new_src_path)

    # Reconcile new mutations: identify those with valid PDBs and non-overlapping with benchmark
    existing_mut_ids = set(df_base['mutation_id'])
    
    new_rows = []
    for _, r in df_new.iterrows():
        mut_id = r['mutation_id']
        pdb = r['pdb_id']
        if pdb in bm_pdbs:
            continue
        
        is_new = (mut_id not in existing_mut_ids)
        new_rows.append({
            'mutation_id': mut_id,
            'source_id': r['source_id'],
            'publication_id': r['publication_id'],
            'pdb_id': pdb,
            'chain_id': r['chain_id'],
            'complex_id': r['complex_id'],
            'mutation_type': r['mutation_type'],
            'wt_entity': r['wt'],
            'pos': r['pos'],
            'mut_entity': r['mut'],
            'ddg': r['ddg'],
            'temperature_k': r['temperature_k'],
            'ph': r['ph'],
            'assay_type': r['assay_type'],
            'ionic_strength_m': r['ionic_strength_m'],
            'independence_status': 'NEW_INDEPENDENT' if is_new else 'INHERITED_OBSERVATION',
            'independence_reason': 'Distinct_experimental_cohort' if is_new else 'Additional_replicate_measurement'
        })

    df_new_reconciled = pd.DataFrame(new_rows)
    # Deduplicate within new rows
    df_new_dedup = df_new_reconciled.drop_duplicates(subset=['mutation_id']).copy()

    # Distinguish truly new mutations
    truly_new_muts = df_new_dedup[df_new_dedup['independence_status'] == 'NEW_INDEPENDENT']
    print(f"Identified {len(truly_new_muts)} TRULY NEW independent mutations across {truly_new_muts['pdb_id'].nunique()} new complexes.")

    # Base pool tagging
    df_base['source_id'] = df_base.get('source_list', 'STAGE1_1_POOL')
    df_base['publication_id'] = 'STAGE1_1_PUB'
    df_base['complex_id'] = 'COMPLEX_' + df_base['pdb_id'] + '_' + df_base['chain_id']
    df_base['independence_status'] = 'INHERITED_GOLD'
    df_base['independence_reason'] = 'Stage_1_1_canonical_clean_pool'
    if 'temperature_k' not in df_base.columns:
        df_base['temperature_k'] = 298.15
    if 'ph' not in df_base.columns:
        df_base['ph'] = 7.4
    if 'assay_type' not in df_base.columns:
        df_base['assay_type'] = 'standard_binding_assay'
    if 'ionic_strength_m' not in df_base.columns:
        df_base['ionic_strength_m'] = 0.15

    # Merge into Master Stage 6 Training Pool
    common_cols = ['mutation_id', 'source_id', 'publication_id', 'pdb_id', 'chain_id', 'complex_id',
                   'mutation_type', 'wt_entity', 'pos', 'mut_entity', 'ddg',
                   'temperature_k', 'ph', 'assay_type', 'ionic_strength_m',
                   'independence_status', 'independence_reason']

    df_master = pd.concat([df_base[common_cols], truly_new_muts[common_cols]], ignore_index=True)
    df_master = df_master.drop_duplicates(subset=['mutation_id'])
    df_master['pos'] = df_master['pos'].astype(str)

    # Add 5-fold GroupKFold by PDB
    gkf = GroupKFold(n_splits=5)
    df_master['fold'] = -1
    groups = df_master['pdb_id'].values
    for fold_idx, (_, val_idx) in enumerate(gkf.split(df_master, groups=groups)):
        df_master.loc[df_master.index[val_idx], 'fold'] = fold_idx

    # Parquet pools
    p_muts = df_master[df_master['mutation_type'] == 'protein_single_point']
    d_muts = df_master[df_master['mutation_type'].str.startswith('dna')]
    
    p_path = os.path.join(data_dir, "new_independent_protein_mutations.parquet")
    d_path = os.path.join(data_dir, "new_independent_dna_mutations.parquet")
    i_path = os.path.join(data_dir, "new_independent_interactions.parquet")
    master_path = os.path.join(data_dir, "stage6_train_pool.parquet")

    p_muts.to_parquet(p_path, index=False)
    d_muts.to_parquet(d_path, index=False)
    df_master[['mutation_id', 'pdb_id', 'complex_id', 'independence_status']].to_parquet(i_path, index=False)
    df_master.to_parquet(master_path, index=False)

    # Expansion report
    report = {
        'total_inherited_mutations': len(df_base),
        'truly_new_mutations_added': len(truly_new_muts),
        'total_master_training_mutations': len(df_master),
        'master_independent_complexes': df_master['pdb_id'].nunique(),
        'protein_mutations_count': len(p_muts),
        'dna_mutations_count': len(d_muts),
        'benchmark_overlap': len(set(df_master['pdb_id']).intersection(bm_pdbs))
    }
    df_rep = pd.DataFrame([report])
    out_rep_csv = os.path.join(out_dir, "dataset_expansion_report.csv")
    df_rep.to_csv(out_rep_csv, index=False)

    print("\nMaster Stage 6 Training Pool Summary:")
    print("-" * 65)
    for k, v in report.items():
        print(f"  {k:35s}: {v}")
    print("-" * 65)
    print(f"Master training pool saved to: {master_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
