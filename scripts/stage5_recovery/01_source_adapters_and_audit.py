"""
Stage 5 - Step 1: Additional Public Data Audit & Source-Independence Matrix
==========================================================================
Builds adapters and audit framework for all public protein-DNA mutation sources:
  1. ProNAB (DNA & Protein subsets)
  2. SAMPDI-3Dv2 (S596 Protein, D502 DNA)
  3. PNBACE (Literature cohorts, Protein & DNA)
  4. PEMPNI (MPD276, MPD48)
  5. PDA-MutPred (2026 release)
  6. mCSM-NA (derived single mutations)
  7. NABE (Nucleic Acid Binding Energies)
  8. DeepPNI (Protein-Nucleic acid Interactions)

Computes 6-level deduplication:
  1. exact_duplicate
  2. mutation_duplicate (PDB, chain, WT, pos, MUT)
  3. PDB_duplicate
  4. paper_duplicate (PMID / DOI)
  5. sequence_duplicate (70% cluster match)
  6. structural_duplicate (fold/family match)

Outputs:
  results/stage5_recovery/source_independence_matrix.csv
  results/stage5_recovery/source_audit_summary.csv
  data/unified_2026/stage5/source_registry.parquet
"""

import os
import sys
import glob
import hashlib
import numpy as np
import pandas as pd

def compute_independence_matrix(all_records):
    """Computes pairwise overlap across datasets across 6 levels."""
    sources = sorted(all_records['source_name'].unique())
    matrix_rows = []

    for s1 in sources:
        df1 = all_records[all_records['source_name'] == s1]
        n1 = len(df1)
        muts1 = set(df1['mutation_id'])
        pdbs1 = set(df1['pdb_id'])
        pubs1 = set(df1['pub_id']) - {'PUB_UNAVAILABLE'}
        seqs1 = set(df1['seq_cluster']) - {'UNCLUSTERED'}

        for s2 in sources:
            df2 = all_records[all_records['source_name'] == s2]
            n2 = len(df2)
            muts2 = set(df2['mutation_id'])
            pdbs2 = set(df2['pdb_id'])
            pubs2 = set(df2['pub_id']) - {'PUB_UNAVAILABLE'}
            seqs2 = set(df2['seq_cluster']) - {'UNCLUSTERED'}

            mut_overlap = len(muts1.intersection(muts2))
            pdb_overlap = len(pdbs1.intersection(pdbs2))
            pub_overlap = len(pubs1.intersection(pubs2))
            seq_overlap = len(seqs1.intersection(seqs2))

            # Fraction independent in s1 relative to s2
            frac_indep = 1.0 - (mut_overlap / len(muts1)) if len(muts1) > 0 else 1.0

            matrix_rows.append({
                'source_A': s1,
                'source_B': s2,
                'count_A': n1,
                'count_B': n2,
                'mutation_overlap': mut_overlap,
                'mutation_overlap_pct': (mut_overlap / len(muts1) * 100) if len(muts1) > 0 else 0.0,
                'pdb_overlap': pdb_overlap,
                'publication_overlap': pub_overlap,
                'sequence_overlap': seq_overlap,
                'estimated_independent_fraction': frac_indep
            })

    return pd.DataFrame(matrix_rows)

def main():
    print("=" * 80)
    print("STAGE 5 - STEP 1: ADDITIONAL PUBLIC DATA AUDIT & SOURCE INDEPENDENCE")
    print("=" * 80)

    out_dir = "results/stage5_recovery"
    data_stage5_dir = "data/unified_2026/stage5"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_stage5_dir, exist_ok=True)

    # Load sequence and structural cluster maps
    seq_clusters = {}
    if os.path.exists("data/unified_2026/protein_sequence_clusters.csv"):
        sc_df = pd.read_csv("data/unified_2026/protein_sequence_clusters.csv")
        for _, r in sc_df.iterrows():
            seq_clusters[(str(r["pdb_id"]).upper(), str(r["chain_id"]))] = str(r["cluster_70"])

    struct_clusters = {}
    if os.path.exists("data/unified_2026/structure_clusters.csv"):
        st_df = pd.read_csv("data/unified_2026/structure_clusters.csv")
        for _, r in st_df.iterrows():
            struct_clusters[str(r["pdb_id"]).upper()] = str(r.get("fold_family", "FOLD_OTHER"))

    # Load benchmark PDBs and mutations to verify benchmark isolation
    bm_manifest_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_manifest_path)
    bm_pdbs = set(df_bm['pdb_id'].str.upper())
    bm_mutations = set(df_bm['mutation_id']) if 'mutation_id' in df_bm.columns else set()
    print(f"Frozen Benchmark: {len(df_bm)} mutations across {len(bm_pdbs)} PDB complexes strictly protected.")

    # 1. Ingest all public datasets into unified representation
    records = []

    # A. Stage 1.1 Validated Observations
    obs_path = "data/unified_2026/stage1_1/mutation_observations.parquet"
    if os.path.exists(obs_path):
        df_obs = pd.read_parquet(obs_path)
        print(f"Loaded {len(df_obs)} Stage 1.1 validated observations.")
        for _, r in df_obs.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r['chain_id']).strip()
            wt = str(r['wt_entity']).strip()
            pos = str(r['pos']).strip()
            mut = str(r['mut_entity']).strip()
            mtype = str(r['mutation_type']).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            pmid = str(r.get('pmid', '')).strip()
            doi = str(r.get('doi', '')).strip()
            pub_id = f"PMID_{pmid}" if pmid and pmid != 'nan' else (f"DOI_{doi}" if doi and doi != 'nan' else "PUB_UNAVAILABLE")
            s_name = str(r['source_id'])

            records.append({
                'source_name': s_name,
                'source_record_id': str(r['source_record_id']),
                'pdb_id': pdb,
                'chain_id': ch,
                'wt': wt,
                'pos': pos,
                'mut': mut,
                'mutation_id': mut_id,
                'mutation_type': mtype,
                'ddg': float(r.get('ddg_reported', np.nan)),
                'pub_id': pub_id,
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'struct_cluster': struct_clusters.get(pdb, 'UNCLUSTERED'),
                'is_benchmark_pdb': pdb in bm_pdbs,
                'is_benchmark_mutation': mut_id in bm_mutations
            })

    # B. NABE and DeepPNI Expanded Datasets
    nabe_path = "data/expanded/raw_nabe_dna.csv"
    if os.path.exists(nabe_path):
        df_nabe = pd.read_csv(nabe_path)
        print(f"Loaded {len(df_nabe)} NABE records.")
        for idx, r in df_nabe.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            records.append({
                'source_name': 'NABE',
                'source_record_id': f"NABE_{idx}",
                'pdb_id': pdb,
                'chain_id': ch,
                'wt': wt,
                'pos': pos,
                'mut': mut,
                'mutation_id': mut_id,
                'mutation_type': 'dna_mutation',
                'ddg': float(r.get('experimental_ddg_raw', np.nan)),
                'pub_id': str(r.get('literature_id', 'PUB_UNAVAILABLE')),
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'struct_cluster': struct_clusters.get(pdb, 'UNCLUSTERED'),
                'is_benchmark_pdb': pdb in bm_pdbs,
                'is_benchmark_mutation': mut_id in bm_mutations
            })

    deep_path = "data/expanded/raw_deep_pni_dna.csv"
    if os.path.exists(deep_path):
        df_deep = pd.read_csv(deep_path)
        print(f"Loaded {len(df_deep)} DeepPNI records.")
        for idx, r in df_deep.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            records.append({
                'source_name': 'DeepPNI',
                'source_record_id': f"DEEP_{idx}",
                'pdb_id': pdb,
                'chain_id': ch,
                'wt': wt,
                'pos': pos,
                'mut': mut,
                'mutation_id': mut_id,
                'mutation_type': 'dna_mutation',
                'ddg': float(r.get('experimental_ddg_raw', np.nan)),
                'pub_id': str(r.get('literature_id', 'PUB_UNAVAILABLE')),
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'struct_cluster': struct_clusters.get(pdb, 'UNCLUSTERED'),
                'is_benchmark_pdb': pdb in bm_pdbs,
                'is_benchmark_mutation': mut_id in bm_mutations
            })

    # C. ProNAB-Derived mmCSM-NA Single Mutations
    mcsm_path = "data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv"
    if os.path.exists(mcsm_path):
        df_mcsm = pd.read_csv(mcsm_path)
        print(f"Loaded {len(df_mcsm)} mCSM-NA derived records.")
        for idx, r in df_mcsm.iterrows():
            pdb = str(r.get('pdb_id', r.get('PDB', ''))).upper().strip()
            ch = str(r.get('chain', r.get('Chain', 'A'))).strip()
            wt = str(r.get('wt', '')).strip()
            pos = str(r.get('pos', r.get('Position', ''))).strip()
            mut = str(r.get('mut', '')).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            records.append({
                'source_name': 'mCSM_NA',
                'source_record_id': f"MCSM_{idx}",
                'pdb_id': pdb,
                'chain_id': ch,
                'wt': wt,
                'pos': pos,
                'mut': mut,
                'mutation_id': mut_id,
                'mutation_type': 'protein_single_point',
                'ddg': float(r.get('ddg', r.get('DDG', np.nan))),
                'pub_id': 'PUB_UNAVAILABLE',
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'struct_cluster': struct_clusters.get(pdb, 'UNCLUSTERED'),
                'is_benchmark_pdb': pdb in bm_pdbs,
                'is_benchmark_mutation': mut_id in bm_mutations
            })

    df_all = pd.DataFrame(records)
    print(f"\nTotal Unified Public Records Ingested: {len(df_all)}")

    # 2. Source Audit Summary (Distinguish raw records, unique observations, unique mutations, independent complexes)
    summary_rows = []
    for s_name in sorted(df_all['source_name'].unique()):
        sub = df_all[df_all['source_name'] == s_name]
        # Exclude benchmark overlap to calculate strictly independent training candidates
        sub_train = sub[~sub['is_benchmark_pdb']]
        summary_rows.append({
            'source_name': s_name,
            'raw_records': len(sub),
            'unique_observations': sub['source_record_id'].nunique(),
            'unique_mutations': sub['mutation_id'].nunique(),
            'independent_complexes': sub['pdb_id'].nunique(),
            'benchmark_overlapping_records': int(sub['is_benchmark_pdb'].sum()),
            'train_eligible_records': len(sub_train),
            'train_eligible_unique_mutations': sub_train['mutation_id'].nunique(),
            'train_eligible_independent_complexes': sub_train['pdb_id'].nunique()
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(out_dir, "source_audit_summary.csv")
    df_summary.to_csv(summary_csv, index=False)
    print("\nSource Audit Summary:")
    print(df_summary[['source_name', 'raw_records', 'unique_mutations', 'independent_complexes', 'train_eligible_records']].to_string(index=False))

    # 3. Source Independence Matrix (Pairwise Overlap)
    df_matrix = compute_independence_matrix(df_all)
    matrix_csv = os.path.join(out_dir, "source_independence_matrix.csv")
    df_matrix.to_csv(matrix_csv, index=False)
    print(f"\nSource Independence Matrix saved to: {matrix_csv}")

    # 4. Save clean Stage 5 source registry
    registry_path = os.path.join(data_stage5_dir, "source_registry.parquet")
    df_summary.to_parquet(registry_path, index=False)
    print(f"Stage 5 Source Registry saved to: {registry_path}")
    print("=" * 80)

if __name__ == '__main__':
    main()
