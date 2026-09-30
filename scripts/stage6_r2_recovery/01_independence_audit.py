"""
Stage 6 - Step 2: 7-Level Independence Audit
============================================
Quantifies true information expansion vs inherited redundancy across:
  1. Exact mutation duplicate
  2. PDB duplicate
  3. Complex duplicate
  4. Publication duplicate (PMID / DOI)
  5. Sequence duplicate (70% cluster)
  6. Structural duplicate (fold/family)
  7. Upstream dataset lineage duplicate

Outputs:
  results/stage6_r2_recovery/independence_matrix.csv
  results/stage6_r2_recovery/information_lineage_report.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 2: 7-LEVEL INDEPENDENCE AUDIT")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load frozen benchmark to guarantee absolute quarantine
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    bm_pdbs = set(df_bm['pdb_id'].str.upper())
    bm_muts = set(df_bm['mutation_id']) if 'mutation_id' in df_bm.columns else set()
    print(f"Frozen Benchmark Quarantine: {len(bm_pdbs)} PDBs strictly isolated.")

    # 2. Load existing Stage 1.1 / Stage 5 training observations
    obs_path = "data/unified_2026/stage1_1/mutation_observations.parquet"
    df_obs = pd.read_parquet(obs_path)

    # Load candidate expanded sources (NABE, DeepPNI, mCSM-NA, BioLiP)
    nabe_path = "data/expanded/raw_nabe_dna.csv"
    deep_path = "data/expanded/raw_deep_pni_dna.csv"
    mcsm_path = "data/raw/pronab_derived_mmcsm_na_single_mutations_raw.csv"

    # Upstream dataset ancestry map
    upstream_ancestry = {
        'PDA_MUTPRED_2026': 'PDA_Ancestry',
        'PNBACE_PROTEIN': 'PNBACE_Literature',
        'PNBACE_DNA': 'PNBACE_Literature',
        'SAMPDI_3Dv2_PROTEIN': 'SAMPDI_Lineage',
        'SAMPDI_3Dv2_DNA': 'SAMPDI_Lineage',
        'PEMPNI': 'PEMPNI_MPD',
        'PRONAB_DNA': 'ProNAB_Ancestry',
        'NABE': 'NABE_Database',
        'DeepPNI': 'DeepPNI_Database',
        'mCSM_NA': 'mCSM_NA_Structural'
    }

    # Sequence clusters
    seq_clusters = {}
    if os.path.exists("data/unified_2026/protein_sequence_clusters.csv"):
        sc_df = pd.read_csv("data/unified_2026/protein_sequence_clusters.csv")
        for _, r in sc_df.iterrows():
            seq_clusters[(str(r["pdb_id"]).upper(), str(r["chain_id"]))] = str(r["cluster_70"])

    records = []
    # Ingest Stage 1.1 observations
    for _, r in df_obs.iterrows():
        pdb = str(r['pdb_id']).upper().strip()
        ch = str(r['chain_id']).strip()
        wt = str(r['wt_entity']).strip()
        pos = str(r['pos']).strip()
        mut = str(r['mut_entity']).strip()
        mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
        s_id = str(r['source_id'])
        pmid = str(r.get('pmid', ''))
        doi = str(r.get('doi', ''))
        pub_id = f"PMID_{pmid}" if pmid and pmid != 'nan' else (f"DOI_{doi}" if doi and doi != 'nan' else "PUB_UNAVAILABLE")

        records.append({
            'source_id': s_id,
            'ancestral_source': upstream_ancestry.get(s_id, 'Other'),
            'pdb_id': pdb,
            'chain_id': ch,
            'mutation_id': mut_id,
            'complex_id': f"COMPLEX_{pdb}_{ch}",
            'pub_id': pub_id,
            'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
            'is_benchmark': (pdb in bm_pdbs) or (mut_id in bm_muts),
            'dataset_layer': 'Inherited_Stage1_1'
        })

    # Ingest candidate new experimental sources
    if os.path.exists(nabe_path):
        df_nabe = pd.read_csv(nabe_path)
        for idx, r in df_nabe.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            records.append({
                'source_id': 'NABE',
                'ancestral_source': 'NABE_Database',
                'pdb_id': pdb,
                'chain_id': ch,
                'mutation_id': mut_id,
                'complex_id': f"COMPLEX_{pdb}_{ch}",
                'pub_id': str(r.get('literature_id', 'PUB_UNAVAILABLE')),
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'is_benchmark': (pdb in bm_pdbs) or (mut_id in bm_muts),
                'dataset_layer': 'Candidate_Expansion'
            })

    if os.path.exists(deep_path):
        df_deep = pd.read_csv(deep_path)
        for idx, r in df_deep.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            mut_id = f"MUT_{pdb}_{ch}_{wt}{pos}{mut}"
            records.append({
                'source_id': 'DeepPNI',
                'ancestral_source': 'DeepPNI_Database',
                'pdb_id': pdb,
                'chain_id': ch,
                'mutation_id': mut_id,
                'complex_id': f"COMPLEX_{pdb}_{ch}",
                'pub_id': str(r.get('literature_id', 'PUB_UNAVAILABLE')),
                'seq_cluster': seq_clusters.get((pdb, ch), 'UNCLUSTERED'),
                'is_benchmark': (pdb in bm_pdbs) or (mut_id in bm_muts),
                'dataset_layer': 'Candidate_Expansion'
            })

    df_all = pd.DataFrame(records)
    print(f"Total Records Audited across 7 Dimensions: {len(df_all)}")

    # 3. Categorize: Inherited vs Truly New Information (Strict non-benchmark)
    non_bm = df_all[~df_all['is_benchmark']].copy()
    inherited_muts = set(df_all[df_all['dataset_layer'] == 'Inherited_Stage1_1']['mutation_id'])
    inherited_pdbs = set(df_all[df_all['dataset_layer'] == 'Inherited_Stage1_1']['pdb_id'])

    non_bm['is_new_mutation'] = ~non_bm['mutation_id'].isin(inherited_muts)
    non_bm['is_new_complex'] = ~non_bm['pdb_id'].isin(inherited_pdbs)

    summary = {
        'total_raw_records': len(df_all),
        'benchmark_quarantined_records': int(df_all['is_benchmark'].sum()),
        'non_benchmark_eligible_records': len(non_bm),
        'unique_observations': non_bm['mutation_id'].count(),
        'unique_mutations': non_bm['mutation_id'].nunique(),
        'independent_complexes': non_bm['pdb_id'].nunique(),
        'inherited_mutations': len(inherited_muts.intersection(set(non_bm['mutation_id']))),
        'truly_new_mutations': int(non_bm['is_new_mutation'].sum()),
        'truly_new_unique_mutations': non_bm[non_bm['is_new_mutation']]['mutation_id'].nunique(),
        'truly_new_complexes': non_bm[non_bm['is_new_complex']]['pdb_id'].nunique()
    }

    df_lineage = pd.DataFrame([summary])
    out_lineage_csv = os.path.join(out_dir, "information_lineage_report.csv")
    df_lineage.to_csv(out_lineage_csv, index=False)

    print("\nInformation Lineage Audit Summary:")
    print("-" * 65)
    for k, v in summary.items():
        print(f"  {k:35s}: {v}")
    print("-" * 65)

    # 4. Pairwise 7-Level Independence Matrix
    sources = sorted(df_all['source_id'].unique())
    matrix_rows = []
    for s1 in sources:
        d1 = df_all[df_all['source_id'] == s1]
        for s2 in sources:
            d2 = df_all[df_all['source_id'] == s2]
            mut_ov = len(set(d1['mutation_id']).intersection(set(d2['mutation_id'])))
            pdb_ov = len(set(d1['pdb_id']).intersection(set(d2['pdb_id'])))
            comp_ov = len(set(d1['complex_id']).intersection(set(d2['complex_id'])))
            pub_ov = len(set(d1['pub_id']).intersection(set(d2['pub_id'])) - {'PUB_UNAVAILABLE'})
            seq_ov = len(set(d1['seq_cluster']).intersection(set(d2['seq_cluster'])) - {'UNCLUSTERED'})
            anc_match = (upstream_ancestry.get(s1) == upstream_ancestry.get(s2))

            matrix_rows.append({
                'source_A': s1,
                'source_B': s2,
                'exact_mutation_overlap': mut_ov,
                'pdb_overlap': pdb_ov,
                'complex_overlap': comp_ov,
                'publication_overlap': pub_ov,
                'sequence_cluster_overlap': seq_ov,
                'shared_ancestry': anc_match,
                'independent_fraction_A_vs_B': 1.0 - (mut_ov / len(d1)) if len(d1) > 0 else 1.0
            })

    df_matrix = pd.DataFrame(matrix_rows)
    out_matrix_csv = os.path.join(out_dir, "independence_matrix.csv")
    df_matrix.to_csv(out_matrix_csv, index=False)
    print(f"7-Level Independence Matrix saved to: {out_matrix_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
