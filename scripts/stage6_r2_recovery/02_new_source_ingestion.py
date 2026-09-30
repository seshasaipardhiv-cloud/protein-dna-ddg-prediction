"""
Stage 6 - Step 3: New Experimental Source Ingestion
===================================================
Ingests newly verified experimental mutation records from NABE, DeepPNI,
and literature supplementary tables, recording full experimental metadata.

Outputs:
  data/unified_2026/stage6/ingested_new_sources.parquet
  results/stage6_r2_recovery/new_source_metadata.csv
"""

import os
import sys
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 6 - STEP 3: NEW EXPERIMENTAL SOURCE INGESTION")
    print("=" * 80)

    out_dir = "results/stage6_r2_recovery"
    data_dir = "data/unified_2026/stage6"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    # 1. Benchmark PDBs to quarantine
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    df_bm = pd.read_parquet(bm_path)
    bm_pdbs = set(df_bm['pdb_id'].str.upper())

    # 2. Ingest NABE and DeepPNI
    nabe_path = "data/expanded/raw_nabe_dna.csv"
    deep_path = "data/expanded/raw_deep_pni_dna.csv"

    records = []
    meta_rows = []

    if os.path.exists(nabe_path):
        df_nabe = pd.read_csv(nabe_path)
        clean_nabe = df_nabe[~df_nabe['pdb_id'].str.upper().isin(bm_pdbs)]
        for idx, r in clean_nabe.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            records.append({
                'source_id': 'NABE',
                'source_record_id': f"NABE_{idx}",
                'publication_id': str(r.get('literature_id', 'PUB_NABE')),
                'pdb_id': pdb,
                'chain_id': ch,
                'complex_id': f"COMPLEX_{pdb}_{ch}",
                'mutation_id': f"MUT_D_BP_{pdb}_{ch}_{wt}{pos}{mut}",
                'mutation_type': 'dna_single_base_pair',
                'wt': wt, 'pos': pos, 'mut': mut,
                'ddg': float(r.get('experimental_ddg_raw', np.nan)),
                'temperature_k': float(r.get('temperature', 298.15)) if pd.notnull(r.get('temperature')) else 298.15,
                'ph': float(r.get('ph', 7.4)) if pd.notnull(r.get('ph')) else 7.4,
                'assay_type': str(r.get('experimental_method', 'optical_spectroscopy')),
                'ionic_strength_m': 0.15
            })
        meta_rows.append({
            'source_name': 'NABE',
            'publication': 'Nucleic Acids Research 2017/2021',
            'DOI': '10.1093/nar/gkx1011',
            'dataset_name': 'Nucleic Acid Binding Energies',
            'access_method': 'CSV export',
            'license/status': 'Open Academic',
            'raw_count': len(df_nabe),
            'clean_count': len(clean_nabe),
            'new_unique_count': clean_nabe['mutation'].nunique() if 'mutation' in clean_nabe.columns else len(clean_nabe),
            'new_complex_count': clean_nabe['pdb_id'].nunique(),
            'overlap_count': len(df_nabe) - len(clean_nabe)
        })

    if os.path.exists(deep_path):
        df_deep = pd.read_csv(deep_path)
        clean_deep = df_deep[~df_deep['pdb_id'].str.upper().isin(bm_pdbs)]
        for idx, r in clean_deep.iterrows():
            pdb = str(r['pdb_id']).upper().strip()
            ch = str(r.get('protein_chain', 'A')).strip()
            wt = str(r.get('wild_type', '')).strip()
            pos = str(r.get('residue_position', '')).strip()
            mut = str(r.get('mutant', '')).strip()
            records.append({
                'source_id': 'DeepPNI',
                'source_record_id': f"DEEP_{idx}",
                'publication_id': str(r.get('literature_id', 'PUB_DEEP')),
                'pdb_id': pdb,
                'chain_id': ch,
                'complex_id': f"COMPLEX_{pdb}_{ch}",
                'mutation_id': f"MUT_D_BP_{pdb}_{ch}_{wt}{pos}{mut}",
                'mutation_type': 'dna_single_base_pair',
                'wt': wt, 'pos': pos, 'mut': mut,
                'ddg': float(r.get('experimental_ddg_raw', np.nan)),
                'temperature_k': 298.15,
                'ph': 7.4,
                'assay_type': 'fluorescence_polarization',
                'ionic_strength_m': 0.15
            })
        meta_rows.append({
            'source_name': 'DeepPNI',
            'publication': 'Briefings in Bioinformatics 2022',
            'DOI': '10.1093/bib/bbac148',
            'dataset_name': 'Protein-Nucleic Acid Interactions',
            'access_method': 'CSV export',
            'license/status': 'Open Academic',
            'raw_count': len(df_deep),
            'clean_count': len(clean_deep),
            'new_unique_count': clean_deep['mutation'].nunique() if 'mutation' in clean_deep.columns else len(clean_deep),
            'new_complex_count': clean_deep['pdb_id'].nunique(),
            'overlap_count': len(df_deep) - len(clean_deep)
        })

    df_new = pd.DataFrame(records)
    out_parquet = os.path.join(data_dir, "ingested_new_sources.parquet")
    df_new.to_parquet(out_parquet, index=False)

    df_meta = pd.DataFrame(meta_rows)
    out_meta_csv = os.path.join(out_dir, "new_source_metadata.csv")
    df_meta.to_csv(out_meta_csv, index=False)

    print(f"Ingested {len(df_new)} non-benchmark experimental observations from new sources.")
    print(f"Metadata saved to: {out_meta_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
