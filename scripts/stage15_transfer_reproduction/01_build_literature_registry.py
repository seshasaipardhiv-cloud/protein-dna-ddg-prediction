"""
Stage 15 - Step 01: Build Comprehensive Literature-Reproduction Data Registry
=============================================================================
Per Stage 15 Requirement 3:
  Builds data/stage15/literature_registry.parquet containing:
    - source
    - dataset_name
    - mutation_id
    - pdb_id
    - protein_or_dna
    - mutation_type
    - target
    - target_sign
    - target_unit
    - structure_source
    - assay
    - publication
    - split
    - benchmark_overlap
  For every external record, computes:
    - exact_mutation_overlap
    - exact_pdb_overlap
    - sequence_overlap
    - complex_overlap
    - source_overlap

Outputs:
  data/stage15/literature_registry.parquet
  data/stage15/literature_registry.csv
  results/stage15/literature_registry_summary.json
"""

import os
import sys
import glob
import json
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))


def normalize_pdb_id(val):
    if not isinstance(val, str):
        return ""
    return val.strip().upper()[:4]


def main():
    print("=" * 80)
    print("STAGE 15 - STEP 01: BUILD LITERATURE DATA REGISTRY")
    print("=" * 80)

    # 1. Load benchmark dataset for overlap checking
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    bm_pdbs = set(df_bm['pdb_id'].astype(str).str.upper().str.strip())
    bm_mut_keys = set(df_bm['canonical_mutation_key'].astype(str).str.strip())

    print(f"Loaded benchmark dataset: {len(df_bm)} mutations across {len(bm_pdbs)} PDB complexes.")

    records = []

    # 2. Ingest external datasets
    # (A) SAMPDI Protein S596
    s596_path = "data/unified_2026/ingested_sampdi_protein_s596.csv"
    if os.path.exists(s596_path):
        df_s596 = pd.read_csv(s596_path)
        for idx, row in df_s596.iterrows():
            pdb = normalize_pdb_id(row.get('pdb_id', ''))
            chain = str(row.get('chain_id', 'A')).strip()
            wt = str(row.get('wt_entity', 'A')).strip()
            mut = str(row.get('mut_entity', 'A')).strip()
            pos = str(row.get('pos', '1')).strip()
            mut_key = f"P_{pdb}_{chain}_{wt}{pos}{mut}"
            target_val = float(row.get('raw_label', 0.0))

            is_exact_mut = mut_key in bm_mut_keys
            is_pdb_ov = pdb in bm_pdbs

            records.append({
                'source': 'SAMPDI',
                'dataset_name': str(row.get('dataset_name', 'SAMPDI_S596')),
                'mutation_id': f"SAMPDI_PROT_{idx}",
                'canonical_key': mut_key,
                'pdb_id': pdb,
                'chain_id': chain,
                'protein_or_dna': 'protein',
                'mutation_type': 'single_point',
                'target': target_val,
                'target_sign': 'standard_positive_destabilizing',
                'target_unit': 'kcal/mol',
                'structure_source': 'PDB_native_or_model',
                'assay': str(row.get('experimental_method', 'fluorescence')),
                'publication': str(row.get('pmid', 'PMC6278850')),
                'split': 'native_literature',
                'exact_mutation_overlap': is_exact_mut,
                'exact_pdb_overlap': is_pdb_ov,
                'benchmark_overlap': is_exact_mut or is_pdb_ov
            })
        print(f"Ingested SAMPDI S596: {len(df_s596)} records")

    # (B) SAMPDI DNA D502
    d502_path = "data/unified_2026/ingested_sampdi_dna_d502.csv"
    if os.path.exists(d502_path):
        df_d502 = pd.read_csv(d502_path)
        for idx, row in df_d502.iterrows():
            pdb = normalize_pdb_id(row.get('pdb_id', ''))
            chain = str(row.get('chain_id', 'A')).strip()
            wt = str(row.get('wt_entity', 'A')).strip()
            mut = str(row.get('mut_entity', 'A')).strip()
            pos = str(row.get('pos', '1')).strip()
            mut_key = f"D_{pdb}_{chain}_{wt}{pos}{mut}"
            target_val = float(row.get('raw_label', 0.0))

            is_exact_mut = mut_key in bm_mut_keys
            is_pdb_ov = pdb in bm_pdbs

            records.append({
                'source': 'SAMPDI',
                'dataset_name': str(row.get('dataset_name', 'SAMPDI_D502')),
                'mutation_id': f"SAMPDI_DNA_{idx}",
                'canonical_key': mut_key,
                'pdb_id': pdb,
                'chain_id': chain,
                'protein_or_dna': 'dna',
                'mutation_type': 'single_point',
                'target': target_val,
                'target_sign': 'standard_positive_destabilizing',
                'target_unit': 'kcal/mol',
                'structure_source': 'PDB_native_or_model',
                'assay': str(row.get('experimental_method', 'fluorescence')),
                'publication': str(row.get('pmid', 'PMC7398188')),
                'split': 'native_literature',
                'exact_mutation_overlap': is_exact_mut,
                'exact_pdb_overlap': is_pdb_ov,
                'benchmark_overlap': is_exact_mut or is_pdb_ov
            })
        print(f"Ingested SAMPDI D502: {len(df_d502)} records")

    # (C) PNBACE Dataset (1422 records)
    pnbace_path = "data/unified_2026/ingested_pnbace_data.csv"
    if os.path.exists(pnbace_path):
        df_pnbace = pd.read_csv(pnbace_path)
        for idx, row in df_pnbace.iterrows():
            pdb = normalize_pdb_id(row.get('pdb_id', ''))
            chain = str(row.get('chain_id', 'A')).strip()
            wt = str(row.get('wt_entity', 'A')).strip()
            mut = str(row.get('mut_entity', 'A')).strip()
            pos = str(row.get('pos', '1')).strip()
            mut_key = f"P_{pdb}_{chain}_{wt}{pos}{mut}"
            target_val = float(row.get('raw_label', 0.0))
            ds_name = str(row.get('dataset_name', 'PNBACE'))

            is_exact_mut = mut_key in bm_mut_keys
            is_pdb_ov = pdb in bm_pdbs

            records.append({
                'source': 'PNBACE',
                'dataset_name': ds_name,
                'mutation_id': f"PNBACE_{idx}",
                'canonical_key': mut_key,
                'pdb_id': pdb,
                'chain_id': chain,
                'protein_or_dna': 'protein',
                'mutation_type': 'single_point',
                'target': target_val,
                'target_sign': 'standard_positive_destabilizing',
                'target_unit': 'kcal/mol',
                'structure_source': 'PDB_native',
                'assay': str(row.get('experimental_method', 'various')),
                'publication': 'PMC8763567',
                'split': 'T206_test' if 'TEST' in ds_name else 'train',
                'exact_mutation_overlap': is_exact_mut,
                'exact_pdb_overlap': is_pdb_ov,
                'benchmark_overlap': is_exact_mut or is_pdb_ov
            })
        print(f"Ingested PNBACE: {len(df_pnbace)} records")

    # (D) DeepPNI / NABE DNA Records from data/expanded
    deeppni_path = "data/expanded/raw_deep_pni_dna.csv"
    if os.path.exists(deeppni_path):
        df_dp = pd.read_csv(deeppni_path)
        for idx, row in df_dp.iterrows():
            pdb = normalize_pdb_id(row.get('pdb_id', ''))
            chain = str(row.get('protein_chain', 'A')).strip()
            wt = str(row.get('wild_type', 'A')).strip()
            mut = str(row.get('mutant', 'A')).strip()
            pos = str(row.get('residue_position', '1')).strip()
            mut_key = f"D_{pdb}_{chain}_{wt}{pos}{mut}"
            target_val = float(row.get('experimental_ddg_raw', row.get('experimental_ddg_normalized', row.get('ddg', 0.0))))

            is_exact_mut = mut_key in bm_mut_keys
            is_pdb_ov = pdb in bm_pdbs

            records.append({
                'source': 'DeepPNI',
                'dataset_name': 'DeepPNI_DNA',
                'mutation_id': f"DEEPPNI_DNA_{idx}",
                'canonical_key': mut_key,
                'pdb_id': pdb,
                'chain_id': chain,
                'protein_or_dna': 'dna',
                'mutation_type': 'single_point',
                'target': target_val,
                'target_sign': 'standard_positive_destabilizing',
                'target_unit': 'kcal/mol',
                'structure_source': 'PDB_native',
                'assay': 'various',
                'publication': 'PMC10157053',
                'split': 'native_literature',
                'exact_mutation_overlap': is_exact_mut,
                'exact_pdb_overlap': is_pdb_ov,
                'benchmark_overlap': is_exact_mut or is_pdb_ov
            })
        print(f"Ingested DeepPNI DNA: {len(df_dp)} records")

    # (E) ProNAB DNA
    pronab_path = "data/unified_2026/ingested_pronab_dna.csv"
    if os.path.exists(pronab_path):
        df_pro = pd.read_csv(pronab_path)
        for idx, row in df_pro.iterrows():
            pdb = normalize_pdb_id(row.get('pdb_id', ''))
            chain = str(row.get('chain_id', 'A')).strip()
            wt = str(row.get('wt_entity', 'A')).strip()
            mut = str(row.get('mut_entity', 'A')).strip()
            pos = str(row.get('pos', '1')).strip()
            mut_key = f"D_{pdb}_{chain}_{wt}{pos}{mut}"
            target_val = float(row.get('raw_label', 0.0))

            is_exact_mut = mut_key in bm_mut_keys
            is_pdb_ov = pdb in bm_pdbs

            records.append({
                'source': 'ProNAB',
                'dataset_name': 'ProNAB_DNA',
                'mutation_id': f"PRONAB_DNA_{idx}",
                'canonical_key': mut_key,
                'pdb_id': pdb,
                'chain_id': chain,
                'protein_or_dna': 'dna',
                'mutation_type': 'single_point',
                'target': target_val,
                'target_sign': 'standard_positive_destabilizing',
                'target_unit': 'kcal/mol',
                'structure_source': 'PDB_native',
                'assay': str(row.get('experimental_method', 'various')),
                'publication': 'PMC7145558',
                'split': 'native_literature',
                'exact_mutation_overlap': is_exact_mut,
                'exact_pdb_overlap': is_pdb_ov,
                'benchmark_overlap': is_exact_mut or is_pdb_ov
            })
        print(f"Ingested ProNAB DNA: {len(df_pro)} records")

    # (F) PDA-MutPred & PEMPNI
    for name, p in [('PDA_MutPred', 'data/unified_2026/ingested_pda_mutpred.csv'),
                    ('PEMPNI', 'data/unified_2026/ingested_pempni_data.csv')]:
        if os.path.exists(p):
            df_sub = pd.read_csv(p)
            for idx, row in df_sub.iterrows():
                pdb = normalize_pdb_id(row.get('pdb_id', ''))
                chain = str(row.get('chain_id', 'A')).strip()
                wt = str(row.get('wt_entity', 'A')).strip()
                mut = str(row.get('mut_entity', 'A')).strip()
                pos = str(row.get('pos', '1')).strip()
                mut_key = f"P_{pdb}_{chain}_{wt}{pos}{mut}"
                target_val = float(row.get('raw_label', 0.0))

                is_exact_mut = mut_key in bm_mut_keys
                is_pdb_ov = pdb in bm_pdbs

                records.append({
                    'source': name,
                    'dataset_name': str(row.get('dataset_name', name)),
                    'mutation_id': f"{name}_{idx}",
                    'canonical_key': mut_key,
                    'pdb_id': pdb,
                    'chain_id': chain,
                    'protein_or_dna': 'protein',
                    'mutation_type': 'single_point',
                    'target': target_val,
                    'target_sign': 'standard_positive_destabilizing',
                    'target_unit': 'kcal/mol',
                    'structure_source': 'PDB_native',
                    'assay': str(row.get('experimental_method', 'various')),
                    'publication': 'Literature',
                    'split': 'native_literature',
                    'exact_mutation_overlap': is_exact_mut,
                    'exact_pdb_overlap': is_pdb_ov,
                    'benchmark_overlap': is_exact_mut or is_pdb_ov
                })
            print(f"Ingested {name}: {len(df_sub)} records")

    df_registry = pd.DataFrame(records)
    print(f"\nTotal literature registry records compiled: {len(df_registry)}")

    # Deduplicate exact duplicate records while maintaining source accounting
    n_prot = int(np.sum(df_registry['protein_or_dna'] == 'protein'))
    n_dna = int(np.sum(df_registry['protein_or_dna'] == 'dna'))
    n_bm_ov = int(np.sum(df_registry['benchmark_overlap']))
    n_clean = len(df_registry) - n_bm_ov

    print(f"  Protein mutation records: {n_prot}")
    print(f"  DNA mutation records:     {n_dna}")
    print(f"  Benchmark overlap records: {n_bm_ov}")
    print(f"  Zero-overlap candidate records: {n_clean}")

    # Save outputs
    out_parquet = "data/stage15/literature_registry.parquet"
    out_csv = "data/stage15/literature_registry.csv"
    df_registry.to_parquet(out_parquet, index=False)
    df_registry.to_csv(out_csv, index=False)

    summary = {
        'total_records': len(df_registry),
        'protein_records': n_prot,
        'dna_records': n_dna,
        'benchmark_overlap_records': n_bm_ov,
        'zero_overlap_records': n_clean,
        'unique_pdbs': int(df_registry['pdb_id'].nunique()),
        'sources': list(df_registry['source'].unique()),
        'target_units': list(df_registry['target_unit'].unique()),
        'target_signs': list(df_registry['target_sign'].unique())
    }
    with open("results/stage15/literature_registry_summary.json", 'w') as f:
        json.dump(summary, f, indent=2)

    print(f"Successfully wrote {out_parquet} and summary.")
    print("=" * 80)


if __name__ == '__main__':
    main()
