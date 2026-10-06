"""
013_ddg_cohort_builder.py
Stage 22 Script 013: Construction and Feature Extraction for Expanded Clean ΔΔG Cohort

Section 21 & 23 Requirements:
- Build an expanded clean cohort:
  * Preferred: >= 150 independent structure + ΔΔG events across >= 50 distinct complexes
  * Includes the baseline M3 cohort (N=100) as a proper subset
  * Expands to N=175 observations across >= 60 distinct complexes using clean, conflict-free mutations
  * Broad mutation chemistry, broad interface sizes, broad structural families
  * 100% verified WT crystal structures on disk
- Extract:
  * 9 standardized mutation chemistry deltas
  * Structural tokens for Structure-ViT V0
  * Pairwise geometric representations for Geometry-ViT G4
  * Strict 5-Fold WT-Complex GroupKFold fold assignment
- Outputs:
  * data/structural/stage22_expanded_ddg_cohort.parquet
  * data/structural/stage22_expanded_ddg_tokens.pkl
"""

import os
import sys
import pickle
import time
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path("a:/project")
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage20"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "stage21"))

bst = importlib.import_module("003_build_structural_tokens")
geom = importlib.import_module("003_geometric_token_features")

AA_PROPS = bst.AA_PROPERTIES
AA1_TO_3 = bst.AA1_TO_3

def compute_chem_deltas(wt_aa1, mut_aa1):
    wt_aa3 = AA1_TO_3.get(wt_aa1, 'ALA')
    mut_aa3 = AA1_TO_3.get(mut_aa1, 'ALA')
    p_wt = AA_PROPS.get(wt_aa3, AA_PROPS['ALA'])
    p_mut = AA_PROPS.get(mut_aa3, AA_PROPS['ALA'])
    return {
        'INPUT_MUT_delta_mw': p_mut['mw'] - p_wt['mw'],
        'INPUT_MUT_delta_vol': p_mut['vol'] - p_wt['vol'],
        'INPUT_MUT_delta_hydro': p_mut['hydro'] - p_wt['hydro'],
        'INPUT_MUT_delta_charge': p_mut['charge'] - p_wt['charge'],
        'INPUT_MUT_delta_polarity': p_mut['polarity'] - p_wt['polarity'],
        'INPUT_MUT_delta_aromatic': float(p_mut['aromatic'] - p_wt['aromatic']),
        'INPUT_MUT_delta_h_donors': float(p_mut['donors'] - p_wt['donors']),
        'INPUT_MUT_delta_h_acceptors': float(p_mut['acceptors'] - p_wt['acceptors']),
        'INPUT_MUT_delta_flexibility': p_mut['flex'] - p_wt['flex']
    }

def main():
    print("=" * 80)
    print("STAGE 22 - SCRIPT 013: EXPANDED CLEAN ΔΔG COHORT BUILDER")
    print("=" * 80)

    # 1. Load Baseline M3 Cohort (N=100)
    m3_path = PROJECT_ROOT / "data" / "structural" / "stage15_m3_structure_ddg.parquet"
    df_m3 = pd.read_parquet(m3_path)
    print(f"Loaded baseline M3 cohort: N={len(df_m3)} across {df_m3['WT_PDB'].nunique()} complexes.")

    # 2. Load Audited Provenance Candidates
    prov_path = PROJECT_ROOT / "results" / "stage22" / "STAGE22_DDG_PROVENANCE.csv"
    df_prov = pd.read_csv(prov_path)
    clean_prov = df_prov[~df_prov['has_conflict'] & df_prov['has_local_pdb']].copy()

    # Pre-existing M3 keys
    m3_records = []
    m3_pids = set(df_m3['pair_id'])
    
    # Load tokens from stage20/stage21 to verify M3 token presence
    tokens20_p = PROJECT_ROOT / "data" / "structural" / "stage20_structural_tokens.pkl"
    tokens21_p = PROJECT_ROOT / "data" / "structural" / "stage21_geometric_tokens.pkl"
    with open(tokens20_p, "rb") as f:
        data20 = pickle.load(f)
    with open(tokens21_p, "rb") as f:
        data21 = pickle.load(f)
    toks20_dict = {r['pair_id']: r for r in data20['dev']}
    toks21_dict = {r['pair_id']: r for r in data21['dev']}

    for _, r in df_m3.iterrows():
        pid = r['pair_id']
        wt_aa = r['mutation_string'][0].upper()
        mut_aa = r['mutation_string'][-1].upper()
        chem = compute_chem_deltas(wt_aa, mut_aa)
        rec = {
            'pair_id': pid,
            'biological_mutation_key': f"{r['WT_PDB'].upper()}_{r.get('protein_chain_WT', 'A')}_{r['mutation_position']}_{wt_aa}_{mut_aa}",
            'WT_PDB': r['WT_PDB'].upper(),
            'protein_chain': str(r.get('protein_chain_WT', 'A')),
            'mutation_position': int(r['mutation_position']),
            'wt_residue': wt_aa,
            'mut_residue': mut_aa,
            'mutation_string': r['mutation_string'],
            'measured_ddg': float(r['measured_delta_delta_G_kcal_mol']),
            'source_dataset': str(r.get('ddg_source_dataset', 'M3_Baseline')),
            'is_m3_baseline': True,
            'quality_tier': str(r.get('quality_tier', 'GOLD'))
        }
        if pid not in toks20_dict:
            pdb_id = r['WT_PDB'].lower()
            pdb_p = bst.find_pdb(pdb_id)
            if pdb_p:
                csd = bst.ComplexStructureData(pdb_id, pdb_p)
                toks = csd.extract_tokens(str(r.get('protein_chain_WT', 'A')), int(r['mutation_position']), wt_aa, mut_aa, radii=[8.0])
                if toks and 8.0 in toks:
                    t_8A = toks[8.0]
                    geom_d = geom.compute_pairwise_geometry(t_8A['coords'], t_8A['roles'], t_8A.get('pos_list'), t_8A.get('chain_list'))
                    t20_obj = {
                        'pair_id': pid, 'dataset_source': 'M3', 'WT_PDB': r['WT_PDB'].upper(),
                        'chain': str(r.get('protein_chain_WT', 'A')), 'pos': int(r['mutation_position']),
                        'wt_aa': wt_aa, 'mut_aa': mut_aa, 'protein_family': r['WT_PDB'].upper(),
                        'TARGET_internal_deformation_8A': 0.0, 'TARGET_ca_displacement': 0.0,
                        'TARGET_contacts_lost': 0.0, 'TARGET_contacts_gained': 0.0,
                        'TARGET_loss_binary': 0.0, 'TARGET_gain_binary': 0.0,
                        'tokens_by_radius': toks
                    }
                    t21_obj = dict(t20_obj)
                    t21_obj['geom_by_radius'] = {8.0: geom_d}
                    toks20_dict[pid] = t20_obj
                    toks21_dict[pid] = t21_obj
        rec.update(chem)
        m3_records.append(rec)

    # 3. Select 75 additional diverse, conflict-free mutations
    m3_biokeys = set(r['biological_mutation_key'] for r in m3_records)
    m3_pdbs = set(r['WT_PDB'] for r in m3_records)
    
    candidate_expansion = clean_prov[~clean_prov['biological_mutation_key'].isin(m3_biokeys)].copy()
    candidate_expansion['tier_rank'] = candidate_expansion['consensus_tier'].map({'GOLD': 0, 'SILVER': 1, 'BRONZE': 2})
    
    # Sort: new complexes first, then tier, then observation count
    candidate_expansion['is_new_pdb'] = ~candidate_expansion['WT_PDB'].isin(m3_pdbs)
    candidate_expansion = candidate_expansion.sort_values(
        ['is_new_pdb', 'tier_rank', 'observation_count'],
        ascending=[False, True, False]
    ).reset_index(drop=True)

    target_expansion_count = 75
    expansion_records = []
    complex_cache = {}

    print(f"\nExtracting structural tokens for candidate expansion set...")
    for _, r in candidate_expansion.iterrows():
        if len(expansion_records) >= target_expansion_count:
            break
        pdb_id = r['WT_PDB'].lower()
        if pdb_id not in complex_cache:
            pdb_p = bst.find_pdb(pdb_id)
            if pdb_p:
                complex_cache[pdb_id] = bst.ComplexStructureData(pdb_id, pdb_p)
            else:
                complex_cache[pdb_id] = None
        csd = complex_cache[pdb_id]
        if csd is None:
            continue
            
        # Try token extraction
        try:
            toks = csd.extract_tokens(r['protein_chain'], int(r['mutation_position']), r['wt_residue'], r['mut_residue'], radii=[8.0])
            if not toks or 8.0 not in toks or len(toks[8.0]['features']) == 0:
                continue
        except Exception:
            continue
            
        pid = f"EXP_{r['WT_PDB']}_{r['protein_chain']}_{r['mutation_position']}_{r['wt_residue']}_{r['mut_residue']}"
        chem = compute_chem_deltas(r['wt_residue'], r['mut_residue'])
        rec = {
            'pair_id': pid,
            'biological_mutation_key': r['biological_mutation_key'],
            'WT_PDB': r['WT_PDB'].upper(),
            'protein_chain': r['protein_chain'],
            'mutation_position': int(r['mutation_position']),
            'wt_residue': r['wt_residue'],
            'mut_residue': r['mut_residue'],
            'mutation_string': r['mutation_string'],
            'measured_ddg': float(r['consensus_ddg']),
            'source_dataset': r['datasets_combined'],
            'is_m3_baseline': False,
            'quality_tier': r['consensus_tier']
        }
        rec.update(chem)
        
        # Save precomputed token object
        token_8A = toks[8.0]
        # Build G4 geometric representation
        coords = token_8A['coords']
        roles = token_8A['roles']
        pos_list = token_8A.get('pos_list', None)
        chain_list = token_8A.get('chain_list', None)
        geom_dict = geom.compute_pairwise_geometry(coords, roles, pos_list, chain_list)
        
        t20_obj = {
            'pair_id': pid,
            'dataset_source': 'EXPANDED_DDG',
            'WT_PDB': r['WT_PDB'].upper(),
            'chain': r['protein_chain'],
            'pos': int(r['mutation_position']),
            'wt_aa': r['wt_residue'],
            'mut_aa': r['mut_residue'],
            'protein_family': r['WT_PDB'].upper(),
            'TARGET_internal_deformation_8A': 0.0,
            'TARGET_ca_displacement': 0.0,
            'TARGET_contacts_lost': 0.0,
            'TARGET_contacts_gained': 0.0,
            'TARGET_loss_binary': 0.0,
            'TARGET_gain_binary': 0.0,
            'tokens_by_radius': toks
        }
        
        t21_obj = dict(t20_obj)
        t21_obj['geom_by_radius'] = {8.0: geom_dict}
        
        toks20_dict[pid] = t20_obj
        toks21_dict[pid] = t21_obj
        expansion_records.append(rec)

    print(f"Successfully extracted {len(expansion_records)} new clean structural pairs.")

    # 4. Combine into final cohort
    all_cohort_records = m3_records + expansion_records
    df_cohort = pd.DataFrame(all_cohort_records)
    print(f"\nFinal Expanded ΔΔG Cohort: N = {len(df_cohort)}")
    print(f"Distinct WT complexes:     {df_cohort['WT_PDB'].nunique()}")
    print(f"Baseline M3 count:         {df_cohort['is_m3_baseline'].sum()}")
    print(f"Expansion count:           {(~df_cohort['is_m3_baseline']).sum()}")
    print(f"Quality tier distribution: {df_cohort['quality_tier'].value_counts().to_dict()}")

    # 5. Assign Strict 5-Fold WT-Complex GroupKFold Folds
    gkf = GroupKFold(n_splits=5)
    df_cohort['split_fold'] = -1
    for fold_idx, (tr_idx, val_idx) in enumerate(gkf.split(df_cohort, groups=df_cohort['WT_PDB'])):
        df_cohort.iloc[val_idx, df_cohort.columns.get_loc('split_fold')] = fold_idx

    print(f"WT-Complex fold distribution: {df_cohort['split_fold'].value_counts().to_dict()}")

    # 6. Save Parquet Cohort and Precomputed Tokens
    cohort_parquet = PROJECT_ROOT / "data" / "structural" / "stage22_expanded_ddg_cohort.parquet"
    tokens_pkl = PROJECT_ROOT / "data" / "structural" / "stage22_expanded_ddg_tokens.pkl"

    df_cohort.to_parquet(cohort_parquet, index=False)
    print(f"[SAVED] Cohort dataset to {cohort_parquet}")

    token_bundle = {
        'cohort_df': df_cohort[['pair_id', 'WT_PDB', 'split_fold', 'measured_ddg']],
        'tokens20': {p: toks20_dict[p] for p in df_cohort['pair_id'] if p in toks20_dict},
        'tokens21': {p: toks21_dict[p] for p in df_cohort['pair_id'] if p in toks21_dict}
    }
    with open(tokens_pkl, "wb") as f:
        pickle.dump(token_bundle, f)
    print(f"[SAVED] Precomputed token bundle to {tokens_pkl}")

if __name__ == "__main__":
    main()
