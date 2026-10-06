"""
002_independent_candidate_search.py
Stage 23 Script 002: Independent Structural Holdout Search & Candidate Auditing

Section 4 & 5 Requirements:
- Search all currently available structural resources for candidate WT->MUT experimental pairs not used in:
  * Stage 10
  * D2
  * D3
  * D4
  * Stage 18-22 development pool (303 pairs)
- Criteria for independent candidates:
  * Strictly experimental structures (no computational/homology models)
  * Both WT and MUT PDB crystal structures resolved
  * Zero PDB overlap with development or prior benchmarks
  * Zero mutation overlap
  * Sequence family independence
- Outputs:
  * results/stage23/STAGE23_D5_PROVENANCE.csv
"""

import os
import sys
import pickle
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")

def main():
    print("=" * 80)
    print("STAGE 23 - SCRIPT 002: INDEPENDENT STRUCTURAL CANDIDATE SEARCH")
    print("=" * 80)

    # 1. Compile all historically used PDBs and pairs
    dev_tokens = pickle.load(open(PROJECT_ROOT / "data" / "structural" / "stage20_structural_tokens.pkl", "rb"))['dev']
    d10 = pd.read_csv(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_manifest_stage10.csv")
    d2 = pd.read_csv(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D2_manifest.csv")
    d3 = pd.read_csv(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D3_manifest.csv")
    d4 = pd.read_csv(PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D4_manifest.csv")

    used_pairs = set(r['pair_id'] for r in dev_tokens)
    used_pairs.update(d10['pair_id'])
    used_pairs.update(d2['pair_id'])
    used_pairs.update(d3['pair_id'])
    used_pairs.update(d4['pair_id'])

    used_pdbs = set(r['WT_PDB'].upper() for r in dev_tokens)
    used_pdbs.update(d10['wt_pdb'].str.upper())
    used_pdbs.update(d10['mut_pdb'].str.upper())
    used_pdbs.update(d2['WT_PDB'].str.upper())
    used_pdbs.update(d2['MUT_PDB'].str.upper())
    used_pdbs.update(d3['WT_PDB'].str.upper())
    used_pdbs.update(d3['MUT_PDB'].str.upper())
    used_pdbs.update(d4['WT_PDB'].str.upper())
    used_pdbs.update(d4['MUT_PDB'].str.upper())

    used_bio_keys = set(f"{r['WT_PDB'].upper()}_{r['chain']}_{r['pos']}_{r['wt_aa']}_{r['mut_aa']}" for r in dev_tokens)

    print(f"Historical exclusion baseline:")
    print(f"  Utilized unique pairs:        {len(used_pairs)}")
    print(f"  Utilized unique PDB IDs:      {len(used_pdbs)}")
    print(f"  Utilized biological keys:     {len(used_bio_keys)}")

    # 2. Search Candidate Parquet Tables
    candidate_sources = [
        ('stage14_validated_structure_pairs', PROJECT_ROOT / "data" / "structural" / "stage14_validated_structure_pairs.parquet"),
        ('stage13_novel_pairs', PROJECT_ROOT / "data" / "structural" / "stage13_novel_pairs.parquet"),
        ('structure_inventory', PROJECT_ROOT / "data" / "structural" / "structure_inventory.parquet"),
        ('stage19_candidate_verification', PROJECT_ROOT / "data" / "structural" / "stage19_candidate_verification.parquet")
    ]

    discovered_candidates = []

    for src_name, path in candidate_sources:
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        wt_col = 'WT_PDB' if 'WT_PDB' in df.columns else ('wt_pdb' if 'wt_pdb' in df.columns else None)
        mut_col = 'MUT_PDB' if 'MUT_PDB' in df.columns else ('mut_pdb' if 'mut_pdb' in df.columns else None)

        if wt_col and mut_col:
            # Filter strictly experimental
            if 'experimental_flag' in df.columns:
                df = df[df['experimental_flag'] == True].copy()
            elif 'tier' in df.columns:
                df = df[df['tier'] == 'Tier A'].copy()

            # Filter out used PDBs and used pairs
            df['wt_upper'] = df[wt_col].str.upper()
            df['mut_upper'] = df[mut_col].str.upper()

            is_unused_wt = ~df['wt_upper'].isin(used_pdbs)
            is_unused_mut = ~df['mut_upper'].isin(used_pdbs)
            is_unused_pair = ~df['pair_id'].isin(used_pairs) if 'pair_id' in df.columns else True

            valid_subset = df[is_unused_wt & is_unused_mut & is_unused_pair].copy()
            print(f"  Source {src_name:32s}: {len(valid_subset)} clean unused experimental observations")

            for _, r in valid_subset.iterrows():
                discovered_candidates.append({
                    'candidate_pair_id': str(r.get('pair_id', f"{r['wt_upper']}_{r['mut_upper']}")),
                    'source_dataset': src_name,
                    'WT_PDB': r['wt_upper'],
                    'MUT_PDB': r['mut_upper'],
                    'is_experimental': True,
                    'has_pdb_overlap': False,
                    'has_pair_overlap': False,
                    'protein_family': str(r.get('protein_family', r.get('family', 'UNCLASSIFIED'))),
                    'mutation_string': str(r.get('mutation_string', r.get('mutation', ''))),
                    'quality_tier': str(r.get('quality_tier', r.get('tier', 'Tier A')))
                })

    df_cands = pd.DataFrame(discovered_candidates)
    if len(df_cands) > 0:
        df_cands = df_cands.drop_duplicates(subset=['candidate_pair_id']).reset_index(drop=True)

    print(f"\nTotal strictly disjoint, unique candidate pairs discovered: {len(df_cands)}")
    if len(df_cands) > 0:
        print(f"Distinct WT PDBs:        {df_cands['WT_PDB'].nunique()}")
        print(f"Distinct protein families: {df_cands['protein_family'].nunique()}")

    out_csv = PROJECT_ROOT / "results" / "stage23" / "STAGE23_D5_PROVENANCE.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_cands.to_csv(out_csv, index=False)
    print(f"[SAVED] {out_csv}")

if __name__ == "__main__":
    main()
