"""
011_ddg_candidate_discovery.py
Stage 22 Script 011: Comprehensive ΔΔG Candidate Discovery and Structural Cross-Matching

Section 20 & 21 Requirements:
- Search for additional paired experimental structure + experimental affinity observations:
  * Mutation structure paper supplements / PDB-linked binding studies
  * ProNAB-like datasets (ProNAB mmCSM-NA DNA)
  * SAMPDI/PDB-linked resources (SAMPDI S596, S419, D463)
  * PDA MutPred datasets (PDA_MUTPRED_TRAIN, EXTERNAL, BLIND)
  * PNBACE datasets (PNBACE_SAMPDI, T298, PEMPNI, T206)
  * Unified canonical clean pool (canonical_clean_train_pool.parquet)
  * Existing M3 cohort (stage15_m3_structure_ddg.parquet)
- Every candidate must have:
  * Exact WT structure (verified on disk)
  * Exact mutation (chain, position, WT AA, MUT AA)
  * Experimental affinity (DeltaDeltaG in kcal/mol)
  * Provenance / source database / PMID / DOI
  * Complex identity / PDB ID
- Output: results/stage22/STAGE22_DDG_CANDIDATES.csv
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("a:/project")
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage20"))

def get_available_pdbs():
    pdb_dirs = [
        PROJECT_ROOT / "data" / "raw" / "pdb",
        PROJECT_ROOT / "data" / "raw" / "expanded_pdbs"
    ]
    avail = {}
    for d in pdb_dirs:
        if not d.exists(): continue
        for f in d.glob("*.pdb"):
            avail[f.stem.lower()] = str(f)
        for f in d.glob("*.cif"):
            avail[f.stem.lower()] = str(f)
    return avail

def normalize_mutation(mut_str):
    if not isinstance(mut_str, str) or len(mut_str) < 3:
        return None, None, None
    wt = mut_str[0].upper()
    mut = mut_str[-1].upper()
    try:
        pos = int(mut_str[1:-1])
        return wt, pos, mut
    except ValueError:
        return None, None, None

def main():
    print("=" * 80)
    print("STAGE 22 - SCRIPT 011: ΔΔG CANDIDATE DISCOVERY AND STRUCTURAL MATCHING")
    print("=" * 80)

    avail_pdbs = get_available_pdbs()
    print(f"Total available PDB structures on disk: {len(avail_pdbs)}")

    candidates = []

    # Source 1: Stage 15 M3 Cohort (N=100)
    m3_path = PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet"
    if m3_path.exists():
        df_m3 = pd.read_parquet(m3_path)
        print(f"Loaded Stage 15 M3 cohort: {len(df_m3)} pairs")
        for _, r in df_m3.iterrows():
            wt_pdb = str(r['WT_PDB']).strip().lower()
            candidates.append({
                'candidate_id': f"M3_{r['pair_id']}",
                'pair_id': r['pair_id'],
                'source_pool': 'Stage15_M3',
                'source_dataset': r.get('ddg_source_dataset', 'Stage15_M3_Curated'),
                'WT_PDB': wt_pdb.upper(),
                'protein_chain': str(r.get('protein_chain_WT', 'A')).strip(),
                'mutation_position': int(r.get('mutation_position', 0)),
                'wt_residue': str(r['mutation_string'])[0].upper(),
                'mut_residue': str(r['mutation_string'])[-1].upper(),
                'mutation_string': str(r['mutation_string']),
                'measured_ddg': float(r['measured_delta_delta_G_kcal_mol']),
                'experimental_method': str(r.get('ddg_experimental_method', 'Literature_Assay')),
                'temperature_k': float(r.get('temperature_k', 298.15)) if pd.notna(r.get('temperature_k')) else 298.15,
                'ph': float(r.get('ph', 7.4)) if pd.notna(r.get('ph')) else 7.4,
                'pmid': str(r.get('pmid', '')),
                'has_local_pdb': wt_pdb in avail_pdbs,
                'pdb_path': avail_pdbs.get(wt_pdb, ''),
                'quality_tier': str(r.get('quality_tier', 'GOLD'))
            })

    # Source 2: Stage 14 Structure-DDG Links (N=112)
    s14_path = PROJECT_ROOT / "data" / "structural" / "stage14_structure_ddg_links.parquet"
    if s14_path.exists():
        df_s14 = pd.read_parquet(s14_path)
        df_s14_exp = df_s14[df_s14['has_experimental_ddg'] & df_s14['measured_delta_delta_G_kcal_mol'].notna()]
        print(f"Loaded Stage 14 structure-DDG links: {len(df_s14_exp)} pairs")
        for _, r in df_s14_exp.iterrows():
            wt_pdb = str(r['WT_PDB']).strip().lower()
            m_str = str(r['mutation_string'])
            wt_aa, pos, mut_aa = normalize_mutation(m_str)
            candidates.append({
                'candidate_id': f"S14_{r['pair_id']}",
                'pair_id': r['pair_id'],
                'source_pool': 'Stage14_Links',
                'source_dataset': str(r.get('ddg_source_dataset', 'ProNAB_Curated')),
                'WT_PDB': wt_pdb.upper(),
                'protein_chain': str(r.get('protein_chain_WT', 'A')).strip(),
                'mutation_position': pos if pos is not None else 0,
                'wt_residue': wt_aa if wt_aa is not None else '',
                'mut_residue': mut_aa if mut_aa is not None else '',
                'mutation_string': m_str,
                'measured_ddg': float(r['measured_delta_delta_G_kcal_mol']),
                'experimental_method': str(r.get('ddg_experimental_method', 'ProNAB_Literature')),
                'temperature_k': 298.15,
                'ph': 7.4,
                'pmid': str(r.get('pmid', '')),
                'has_local_pdb': wt_pdb in avail_pdbs,
                'pdb_path': avail_pdbs.get(wt_pdb, ''),
                'quality_tier': 'GOLD'
            })

    # Source 3: Stage 12 Raw Candidate Mutations (TYPE C affinity records)
    s12_path = PROJECT_ROOT / "data" / "structural" / "stage12_raw_candidate_mutations.parquet"
    if s12_path.exists():
        df_s12 = pd.read_parquet(s12_path)
        df_s12_aff = df_s12[df_s12['measured_delta_delta_G'].notna()].copy()
        print(f"Loaded Stage 12 raw candidates with affinity: {len(df_s12_aff)} records")
        for _, r in df_s12_aff.iterrows():
            wt_pdb = str(r['WT_PDB']).strip().lower()
            if not wt_pdb or wt_pdb not in avail_pdbs:
                continue
            candidates.append({
                'candidate_id': f"S12_{r['candidate_id']}",
                'pair_id': str(r.get('candidate_id', '')),
                'source_pool': 'Stage12_Raw',
                'source_dataset': str(r.get('source_database', 'Stage12')),
                'WT_PDB': wt_pdb.upper(),
                'protein_chain': str(r.get('protein_chain_WT', 'A')).strip(),
                'mutation_position': int(r['mutation_position']) if pd.notna(r.get('mutation_position')) else 0,
                'wt_residue': str(r.get('mutation_original_residue', '')).strip().upper(),
                'mut_residue': str(r.get('mutation_new_residue', '')).strip().upper(),
                'mutation_string': str(r.get('mutation_string', '')),
                'measured_ddg': float(r['measured_delta_delta_G']),
                'experimental_method': str(r.get('experimental_method', 'Binding_Assay')),
                'temperature_k': 298.15,
                'ph': 7.4,
                'pmid': str(r.get('DOI/PMID', '')),
                'has_local_pdb': True,
                'pdb_path': avail_pdbs[wt_pdb],
                'quality_tier': 'SILVER'
            })

    # Source 4: Canonical Clean Train Pool (canonical_clean_train_pool.parquet)
    clean_path = PROJECT_ROOT / "data" / "unified_2026" / "canonical_clean_train_pool.parquet"
    if clean_path.exists():
        df_clean = pd.read_parquet(clean_path)
        df_clean_prot = df_clean[df_clean['mutation_class'] == 'protein'].copy()
        print(f"Loaded Canonical Clean Pool (Protein): {len(df_clean_prot)} records")
        for _, r in df_clean_prot.iterrows():
            wt_pdb = str(r['pdb_id']).strip().lower()
            if not wt_pdb or wt_pdb not in avail_pdbs:
                continue
            ddg_val = r.get('normalized_ddg_median', r.get('normalized_ddg_mean', np.nan))
            if pd.isna(ddg_val): continue
            candidates.append({
                'candidate_id': f"CLEAN_{r['canonical_mutation_key']}",
                'pair_id': str(r.get('canonical_mutation_key', '')),
                'source_pool': 'Canonical_Clean_Pool',
                'source_dataset': str(r.get('datasets_combined', 'Unified_2026')),
                'WT_PDB': wt_pdb.upper(),
                'protein_chain': str(r.get('chain_id', 'A')).strip(),
                'mutation_position': int(r['pos']) if pd.notna(r.get('pos')) else 0,
                'wt_residue': str(r.get('wt_entity', '')).strip().upper(),
                'mut_residue': str(r.get('mut_entity', '')).strip().upper(),
                'mutation_string': str(r.get('mutation_canonical', '')),
                'measured_ddg': float(ddg_val),
                'experimental_method': str(r.get('experimental_method', 'Biophysical_Assay')),
                'temperature_k': float(r['temperature_k']) if pd.notna(r.get('temperature_k')) else 298.15,
                'ph': float(r['ph']) if pd.notna(r.get('ph')) else 7.4,
                'pmid': str(r.get('pmids_combined', '')),
                'has_local_pdb': True,
                'pdb_path': avail_pdbs[wt_pdb],
                'quality_tier': str(r.get('dataset_tier', 'GOLD')).upper()
            })

    # Source 5: Mutation Structure Mapping V2 (976 records)
    map_path = PROJECT_ROOT / "data" / "processed" / "mutation_structure_mapping_v2.csv"
    if map_path.exists():
        df_map = pd.read_csv(map_path)
        print(f"Loaded Mutation Structure Mapping V2: {len(df_map)} records")
        for _, r in df_map.iterrows():
            wt_pdb = str(r['PDB']).strip().lower()
            if not wt_pdb or wt_pdb not in avail_pdbs:
                continue
            ddg_val = r.get('DeltaDeltaG', np.nan)
            if pd.isna(ddg_val): continue
            candidates.append({
                'candidate_id': f"MAP_{r['Entry_ID']}",
                'pair_id': str(r.get('Entry_ID', '')),
                'source_pool': 'mmCSM_NA_Mapping',
                'source_dataset': 'mmCSM_NA_ProNAB',
                'WT_PDB': wt_pdb.upper(),
                'protein_chain': str(r.get('PDB_Chain', r.get('Dataset_Chain', 'A'))).strip(),
                'mutation_position': int(r.get('PDB_Residue_Number', r.get('Position', 0))),
                'wt_residue': str(r.get('PDB_WT', r.get('Dataset_WT', ''))).strip().upper(),
                'mut_residue': str(r.get('Dataset_Mutant', '')).strip().upper(),
                'mutation_string': f"{r.get('Dataset_WT')}{r.get('Position')}{r.get('Dataset_Mutant')}",
                'measured_ddg': float(ddg_val),
                'experimental_method': 'Literature_Assay',
                'temperature_k': 298.15,
                'ph': 7.4,
                'pmid': '',
                'has_local_pdb': True,
                'pdb_path': avail_pdbs[wt_pdb],
                'quality_tier': 'GOLD'
            })

    df_all_cands = pd.DataFrame(candidates)
    print(f"\nTotal raw candidates collected across 5 sources: {len(df_all_cands)}")
    print(f"Candidates with local PDB file on disk: {df_all_cands['has_local_pdb'].sum()}")
    print(f"Breakdown by source pool:\n{df_all_cands['source_pool'].value_counts()}")

    # Filter to valid entries with complete mutation spec and local PDB
    valid_mask = (
        (df_all_cands['has_local_pdb'] == True) &
        (df_all_cands['WT_PDB'] != '') &
        (df_all_cands['protein_chain'] != '') &
        (df_all_cands['mutation_position'] > 0) &
        (df_all_cands['wt_residue'].str.len() == 1) &
        (df_all_cands['mut_residue'].str.len() == 1) &
        (df_all_cands['wt_residue'] != df_all_cands['mut_residue']) &
        (~df_all_cands['measured_ddg'].isna())
    )
    df_valid = df_all_cands[valid_mask].copy()
    print(f"\nCandidates meeting strict structural mutation criteria: {len(df_valid)}")
    print(f"Distinct WT PDB complexes: {df_valid['WT_PDB'].nunique()}")

    # Define unified biological mutation key: WT_PDB + CHAIN + POS + WT_AA + MUT_AA
    df_valid['biological_mutation_key'] = (
        df_valid['WT_PDB'] + "_" +
        df_valid['protein_chain'] + "_" +
        df_valid['mutation_position'].astype(str) + "_" +
        df_valid['wt_residue'] + "_" +
        df_valid['mut_residue']
    )
    print(f"Distinct biological mutation keys: {df_valid['biological_mutation_key'].nunique()}")

    # Save candidates table
    out_csv = PROJECT_ROOT / "results" / "stage22" / "STAGE22_DDG_CANDIDATES.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_valid.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} ({len(df_valid)} candidates)")

if __name__ == "__main__":
    main()
