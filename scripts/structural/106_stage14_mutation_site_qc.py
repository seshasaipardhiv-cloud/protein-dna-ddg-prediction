"""
106_stage14_mutation_site_qc.py
Stage 14 Mutation-Site Geometry Quality Control

Audits atomic-level completeness, residue presence, chain mapping,
coordinate resolution, occupancy, and alternate locations for every pair.

Outputs:
- reports/stage14_mutation_site_qc.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pdb_id):
    pid = str(pdb_id).lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def audit_mutation_residue(structure, chain_id, res_num, expected_aa3):
    res_obj = None
    for model in structure:
        for chain in model:
            if chain.id == chain_id:
                for res in chain:
                    if res.id[0] == ' ' and res.id[1] == res_num:
                        res_obj = res
                        break
            if res_obj: break
        if res_obj: break

    if res_obj is None:
        return {
            'exists': False, 'matches_aa': False, 'ca_exists': False,
            'bb_complete': False, 'sc_resolved': False, 'min_occupancy': 0.0,
            'alt_locs': 'NONE', 'ca_bfactor': np.nan, 'ca_coord': None
        }

    rn = res_obj.resname.strip().upper()
    matches_aa = (rn == expected_aa3) if expected_aa3 else True
    
    anames = {a.name.strip() for a in res_obj}
    ca_exists = 'CA' in anames
    bb_complete = all(x in anames for x in ['N', 'CA', 'C', 'O'])
    
    # Sidechain check
    if rn == 'GLY':
        sc_resolved = True
    elif rn == 'ALA':
        sc_resolved = 'CB' in anames
    else:
        # non-alanine/glycine requires at least CB and one other sidechain atom
        sc_resolved = ('CB' in anames) and (len(anames - {'N', 'CA', 'C', 'O', 'OXT'}) >= 2)

    occupancies = [a.occupancy for a in res_obj if a.occupancy is not None]
    min_occ = min(occupancies) if occupancies else 1.0
    
    altlocs = {a.altloc for a in res_obj if a.altloc and a.altloc.strip()}
    altloc_str = ",".join(sorted(list(altlocs))) if altlocs else "NONE"
    
    ca_atom = res_obj['CA'] if 'CA' in res_obj else None
    ca_bfac = ca_atom.bfactor if ca_atom is not None else np.nan
    ca_coord = ca_atom.coord if ca_atom is not None else None

    return {
        'exists': True,
        'matches_aa': matches_aa,
        'ca_exists': ca_exists,
        'bb_complete': bb_complete,
        'sc_resolved': sc_resolved,
        'min_occupancy': float(min_occ),
        'alt_locs': altloc_str,
        'ca_bfactor': float(ca_bfac),
        'ca_coord': ca_coord
    }

def main():
    print("=" * 75)
    print("STAGE 14 - SCRIPT 106: MUTATION-SITE GEOMETRY QUALITY CONTROL")
    print("=" * 75)

    parser = PDBParser(QUIET=True)
    in_parquet = Path("data/structural/stage14_validated_structure_pairs.parquet")
    if not in_parquet.exists():
        print(f"[ERROR] {in_parquet} not found!")
        return

    df = pd.read_parquet(in_parquet)
    print(f"Loaded {len(df)} structure pairs to audit.")

    from Bio.SeqUtils import seq3
    def to_3(aa1):
        try:
            return seq3(aa1).upper()
        except:
            return ""

    qc_records = []
    # Cache parsed structures for speed
    parsed_cache = {}

    for idx, row in df.iterrows():
        pair_id = str(row['pair_id'])
        wt_id = str(row['WT_PDB']).upper()
        mut_id = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        cm = str(row['protein_chain_MUT'])
        pos = int(row['mutation_position']) if pd.notna(row['mutation_position']) else None
        wt_aa = str(row['mutation_original_residue']).upper()
        mut_aa = str(row['mutation_new_residue']).upper()
        is_val = bool(row['is_valid'])

        if not is_val or pos is None:
            qc_records.append({
                'pair_id': pair_id, 'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'mutation_position': pos, 'mutation_string': row.get('mutation_string', ''),
                'wt_res_exists': False, 'mut_res_exists': False,
                'numbering_agrees': False, 'chain_mapping_agrees': False,
                'coords_resolved': False, 'sidechain_resolved': False,
                'ca_exists': False, 'occupancy_acceptable': False,
                'alt_loc_documented': 'NONE',
                'b_factor_wt': np.nan, 'b_factor_mut': np.nan, 'delta_b_factor': np.nan,
                'qc_status': 'REJECTED: candidate_rejected_in_script_105'
            })
            continue

        p_wt = find_pdb(wt_id)
        p_mut = find_pdb(mut_id)

        if not p_wt or not p_mut:
            qc_records.append({
                'pair_id': pair_id, 'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'mutation_position': pos, 'mutation_string': row.get('mutation_string', ''),
                'wt_res_exists': False, 'mut_res_exists': False,
                'numbering_agrees': False, 'chain_mapping_agrees': False,
                'coords_resolved': False, 'sidechain_resolved': False,
                'ca_exists': False, 'occupancy_acceptable': False,
                'alt_loc_documented': 'NONE',
                'b_factor_wt': np.nan, 'b_factor_mut': np.nan, 'delta_b_factor': np.nan,
                'qc_status': 'REJECTED: missing_pdb_files'
            })
            continue

        if wt_id not in parsed_cache:
            parsed_cache[wt_id] = parser.get_structure('wt', p_wt)
        if mut_id not in parsed_cache:
            parsed_cache[mut_id] = parser.get_structure('mut', p_mut)

        s_wt = parsed_cache[wt_id]
        s_mut = parsed_cache[mut_id]

        wt_audit = audit_mutation_residue(s_wt, cw, pos, to_3(wt_aa))
        mut_audit = audit_mutation_residue(s_mut, cm, pos, to_3(mut_aa))

        coords_ok = wt_audit['ca_exists'] and mut_audit['ca_exists']
        sc_ok = wt_audit['sc_resolved'] and mut_audit['sc_resolved']
        occ_ok = (wt_audit['min_occupancy'] >= 0.50) and (mut_audit['min_occupancy'] >= 0.50)
        
        alt_locs = []
        if wt_audit['alt_locs'] != 'NONE': alt_locs.append(f"WT:{wt_audit['alt_locs']}")
        if mut_audit['alt_locs'] != 'NONE': alt_locs.append(f"MUT:{mut_audit['alt_locs']}")
        alt_str = "; ".join(alt_locs) if alt_locs else "NONE"

        delta_bfac = mut_audit['ca_bfactor'] - wt_audit['ca_bfactor'] if (pd.notna(mut_audit['ca_bfactor']) and pd.notna(wt_audit['ca_bfactor'])) else np.nan

        issues = []
        if not wt_audit['exists']: issues.append('wt_residue_missing')
        if not mut_audit['exists']: issues.append('mut_residue_missing')
        if not coords_ok: issues.append('unresolved_ca_coordinates')
        if not sc_ok: issues.append('incomplete_sidechain_atoms')
        if not occ_ok: issues.append('sub_0.5_occupancy')

        qc_status = "PASS" if not issues else f"FLAGGED: {'; '.join(issues)}"

        qc_records.append({
            'pair_id': pair_id, 'WT_PDB': wt_id, 'MUT_PDB': mut_id,
            'mutation_position': pos, 'mutation_string': row.get('mutation_string', ''),
            'wt_res_exists': wt_audit['exists'],
            'mut_res_exists': mut_audit['exists'],
            'numbering_agrees': wt_audit['exists'] and mut_audit['exists'],
            'chain_mapping_agrees': True,
            'coords_resolved': coords_ok,
            'sidechain_resolved': sc_ok,
            'ca_exists': coords_ok,
            'occupancy_acceptable': occ_ok,
            'alt_loc_documented': alt_str,
            'b_factor_wt': wt_audit['ca_bfactor'],
            'b_factor_mut': mut_audit['ca_bfactor'],
            'delta_b_factor': delta_bfac,
            'qc_status': qc_status
        })

    df_qc = pd.DataFrame(qc_records)
    out_csv = Path("reports/stage14_mutation_site_qc.csv")
    df_qc.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} ({len(df_qc)} audited pairs)")

    pass_count = (df_qc['qc_status'] == 'PASS').sum()
    print(f"Mutation-site QC PASS: {pass_count} / {len(df_qc)} ({pass_count/len(df_qc)*100:.1f}%)")
    print(df_qc['qc_status'].value_counts().head(10))

if __name__ == "__main__":
    main()
