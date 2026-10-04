"""
107_stage14_interface_qc.py
Stage 14 DNA Interface Verification & Spatial Shell Classification

Audits DNA presence, interacting DNA chains, spatial proximity to DNA,
and classifies mutations into:
- DIRECT_INTERFACE (<= 5.0 A)
- FIRST_SHELL (5.0 - 8.0 A)
- SECOND_SHELL (8.0 - 12.0 A)
- DISTAL (> 12.0 A)

Outputs:
- data/structural/stage14_quality_control.parquet
"""

import os
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser, NeighborSearch

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pdb_id):
    pid = str(pdb_id).lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def extract_atoms(structure):
    prot_atoms = []
    dna_atoms = []
    dna_by_chain = {}
    mut_site_ca = {}
    for model in structure:
        for chain in model:
            cid = chain.id
            for res in chain:
                if res.id[0] != ' ': continue
                rn = res.resname.strip().upper()
                rnum = res.id[1]
                if rn in AA3:
                    for atom in res:
                        prot_atoms.append(atom)
                        if atom.name.strip() == 'CA':
                            mut_site_ca[(cid, rnum)] = atom
                elif rn in DNA3:
                    for atom in res:
                        dna_atoms.append(atom)
                        if cid not in dna_by_chain:
                            dna_by_chain[cid] = []
                        dna_by_chain[cid].append(atom)
        break
    return prot_atoms, dna_atoms, dna_by_chain, mut_site_ca

def main():
    print("=" * 75)
    print("STAGE 14 - SCRIPT 107: DNA INTERFACE QC & SPATIAL SHELL CLASSIFICATION")
    print("=" * 75)

    in_parquet = Path("data/structural/stage14_validated_structure_pairs.parquet")
    if not in_parquet.exists():
        print(f"[ERROR] {in_parquet} missing!")
        return

    df = pd.read_parquet(in_parquet)
    print(f"Loaded {len(df)} pairs for interface analysis.")

    parser = PDBParser(QUIET=True)
    parsed_cache = {}

    qc_records = []
    for idx, row in df.iterrows():
        pair_id = str(row['pair_id'])
        wt_id = str(row['WT_PDB']).upper()
        mut_id = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        pos = int(row['mutation_position']) if pd.notna(row['mutation_position']) else None
        is_val = bool(row['is_valid'])

        if not is_val or pos is None:
            qc_records.append({
                'pair_id': pair_id, 'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'dna_present': False, 'dna_atom_count_wt': 0, 'dna_atom_count_mut': 0,
                'interacting_dna_chains': 'NONE',
                'mutation_to_dna_dist': np.nan,
                'mutation_to_interface_dist': np.nan,
                'interface_classification': 'DISTAL',
                'is_interface_mutation': False,
                'composite_quality_score': 0.0,
                'quality_tier': 'REJECTED'
            })
            continue

        p_wt = find_pdb(wt_id)
        p_mut = find_pdb(mut_id)

        if not p_wt or not p_mut:
            qc_records.append({
                'pair_id': pair_id, 'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'dna_present': False, 'dna_atom_count_wt': 0, 'dna_atom_count_mut': 0,
                'interacting_dna_chains': 'NONE',
                'mutation_to_dna_dist': np.nan,
                'mutation_to_interface_dist': np.nan,
                'interface_classification': 'DISTAL',
                'is_interface_mutation': False,
                'composite_quality_score': 0.0,
                'quality_tier': 'REJECTED'
            })
            continue

        if wt_id not in parsed_cache:
            parsed_cache[wt_id] = parser.get_structure('wt', p_wt)
        if mut_id not in parsed_cache:
            parsed_cache[mut_id] = parser.get_structure('mut', p_mut)

        s_wt = parsed_cache[wt_id]
        s_mut = parsed_cache[mut_id]

        wt_prot, wt_dna, wt_dna_c, wt_cas = extract_atoms(s_wt)
        mut_prot, mut_dna, mut_dna_c, mut_cas = extract_atoms(s_mut)

        has_dna = (len(wt_dna) >= 20) and (len(mut_dna) >= 20)
        
        # Interacting DNA chains (heavy atoms <= 4.5A of protein)
        interacting_chains = []
        if wt_dna and wt_prot:
            ns_prot = NeighborSearch(wt_prot)
            for cid, datoms in wt_dna_c.items():
                close = False
                for da in datoms:
                    if len(ns_prot.search(da.coord, 4.5)) > 0:
                        close = True
                        break
                if close:
                    interacting_chains.append(cid)

        int_chains_str = ",".join(sorted(interacting_chains)) if interacting_chains else "NONE"

        # Mutation to DNA distance
        m_ca = wt_cas.get((cw, pos))
        if m_ca is not None and len(wt_dna) > 0:
            dna_coords = np.array([a.coord for a in wt_dna])
            dists = np.linalg.norm(dna_coords - m_ca.coord, axis=1)
            mut_dna_dist = float(np.min(dists))
        else:
            mut_dna_dist = np.nan

        # Mutation to interface distance
        # Interface = protein CAs within 6.0A of DNA
        if m_ca is not None and len(wt_dna) > 0:
            ns_dna = NeighborSearch(wt_dna)
            iface_cas = [ca for ca in wt_cas.values() if len(ns_dna.search(ca.coord, 6.0)) > 0]
            if iface_cas:
                iface_coords = np.array([ca.coord for ca in iface_cas])
                if_dists = np.linalg.norm(iface_coords - m_ca.coord, axis=1)
                mut_if_dist = float(np.min(if_dists))
            else:
                mut_if_dist = mut_dna_dist
        else:
            mut_if_dist = np.nan

        # Classification
        if pd.isna(mut_dna_dist):
            cls = "DISTAL"
            is_if = False
        elif mut_dna_dist <= 5.0:
            cls = "DIRECT_INTERFACE"
            is_if = True
        elif mut_dna_dist <= 8.0:
            cls = "FIRST_SHELL"
            is_if = True
        elif mut_dna_dist <= 12.0:
            cls = "SECOND_SHELL"
            is_if = False
        else:
            cls = "DISTAL"
            is_if = False

        # Composite quality score (0.0 to 1.0)
        res_score = max(0.0, 1.0 - (float(row['WT_resolution']) - 1.5) / 2.0)
        rmsd_score = max(0.0, 1.0 - (float(row['global_bb_rmsd']) if pd.notna(row['global_bb_rmsd']) else 4.0) / 4.0)
        dna_score = 1.0 if has_dna else 0.0
        comp_score = 0.4 * res_score + 0.3 * rmsd_score + 0.3 * dna_score

        qc_records.append({
            'pair_id': pair_id,
            'biological_mutation_key': row.get('biological_mutation_key', ''),
            'WT_PDB': wt_id, 'MUT_PDB': mut_id,
            'dna_present': has_dna,
            'dna_atom_count_wt': len(wt_dna),
            'dna_atom_count_mut': len(mut_dna),
            'interacting_dna_chains': int_chains_str,
            'mutation_to_dna_dist': mut_dna_dist,
            'mutation_to_interface_dist': mut_if_dist,
            'interface_classification': cls,
            'is_interface_mutation': is_if,
            'score_resolution': res_score,
            'score_backbone_rmsd': rmsd_score,
            'score_dna_integrity': dna_score,
            'composite_quality_score': comp_score,
            'quality_tier': str(row['quality_tier'])
        })

    df_qc = pd.DataFrame(qc_records)
    out_parquet = Path("data/structural/stage14_quality_control.parquet")
    df_qc.to_parquet(out_parquet, index=False)
    print(f"\n[SAVED] {out_parquet} ({len(df_qc)} records)")

    valid_mask = df_qc['quality_tier'] != 'REJECTED'
    print("\nSpatial Shell Classification (Valid Pairs):")
    print(df_qc[valid_mask]['interface_classification'].value_counts())
    print(f"\nInterface mutations (Direct + First Shell): {df_qc[valid_mask]['is_interface_mutation'].sum()} / {valid_mask.sum()}")

if __name__ == "__main__":
    main()
