"""
04_target_generation.py
Master structural alignment and target generation setup.
Performs structural superposition for all valid WT->MUT pairs (Experimental Tier A + Computational Tier C).
Outputs:
- data/structural/structural_alignment_results.parquet
- reports/structural/04_target_generation.txt
"""

import os
import sys
import glob
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer, NeighborSearch

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

def standardize_resname(rname):
    rname = rname.strip().upper()
    if rname in ['ADE', 'A', 'DA']: return 'DA'
    if rname in ['CYT', 'C', 'DC']: return 'DC'
    if rname in ['GUA', 'G', 'DG']: return 'DG'
    if rname in ['THY', 'T', 'DT']: return 'DT'
    return rname

def extract_backbone_atoms(structure):
    """Extract Ca for protein and P/C4' for DNA."""
    ca_atoms = {}
    p_atoms = {}
    for model in structure:
        for chain in model:
            cid = chain.id
            for res in chain:
                if res.id[0] != ' ':
                    continue
                rnum = res.id[1]
                rname = standardize_resname(res.resname)
                if rname in AA3:
                    for atom in res:
                        if atom.name.strip() == 'CA':
                            ca_atoms[(cid, rnum)] = atom
                elif rname in DNA3:
                    for atom in res:
                        if atom.name.strip() in ['P', "C4'"]:
                            p_atoms[(cid, rnum, atom.name.strip())] = atom
        break
    return ca_atoms, p_atoms

def align_pair(wt_path, mut_path, wt_chain, mut_chain, mut_pos, parser):
    """Align MUT onto WT excluding mutated residue position."""
    try:
        s_wt = parser.get_structure('WT', wt_path)
        s_mut = parser.get_structure('MUT', mut_path)
    except Exception as e:
        return {'alignment_status': 'PARSE_ERROR', 'error': str(e)}

    wt_ca, wt_p = extract_backbone_atoms(s_wt)
    mut_ca, mut_p = extract_backbone_atoms(s_mut)

    fixed_atoms = []
    moving_atoms = []

    # Map protein C-alpha atoms outside mutation site
    for (c, rnum), wt_atom in wt_ca.items():
        if c == wt_chain:
            try:
                if int(rnum) == int(mut_pos):
                    continue
            except (ValueError, TypeError):
                pass
            mut_atom = mut_ca.get((mut_chain, rnum))
            if mut_atom is not None:
                fixed_atoms.append(wt_atom)
                moving_atoms.append(mut_atom)

    # If insufficient, match across all chains
    if len(fixed_atoms) < 15:
        fixed_atoms = []
        moving_atoms = []
        for (c, rnum), wt_atom in wt_ca.items():
            try:
                if c == wt_chain and int(rnum) == int(mut_pos):
                    continue
            except:
                pass
            mut_atom = mut_ca.get((c, rnum))
            if mut_atom is not None:
                fixed_atoms.append(wt_atom)
                moving_atoms.append(mut_atom)

    # Also include DNA backbone atoms (P) if available
    for key, wt_patom in wt_p.items():
        mut_patom = mut_p.get(key)
        if mut_patom is not None:
            fixed_atoms.append(wt_patom)
            moving_atoms.append(mut_patom)

    if len(fixed_atoms) < 5:
        return {
            'alignment_status': 'FAILED_INSUFFICIENT_ATOMS',
            'aligned_atom_count': len(fixed_atoms),
            'global_bb_rmsd': None
        }

    sup = Superimposer()
    sup.set_atoms(fixed_atoms, moving_atoms)
    rmsd = float(sup.rms)

    return {
        'alignment_status': 'SUCCESS',
        'aligned_atom_count': len(fixed_atoms),
        'global_bb_rmsd': rmsd
    }

def main():
    print("=" * 70)
    print("STAGE 2 - SCRIPT 04: TARGET GENERATION & STRUCTURAL ALIGNMENT")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    inv_path = Path("data/structural/structure_inventory.parquet")
    df_inv = pd.read_parquet(inv_path)
    log(f"Loaded master inventory with {len(df_inv)} entries.")

    valid_pairs = df_inv[df_inv['wt_path'].notna() & df_inv['mut_path'].notna()].copy()
    log(f"Found {len(valid_pairs)} valid pairs with existing WT & MUT structure files.")

    parser = PDBParser(QUIET=True)
    alignment_records = []

    log(f"\nAligning all valid pairs...")
    total = len(valid_pairs)
    for idx, (_, row) in enumerate(valid_pairs.iterrows()):
        pair_id = row['pair_id']
        tier = row['tier']
        wt_p = row['wt_path']
        mut_p = row['mut_path']
        wt_c = str(row['wt_chain'])
        mut_c = str(row['mut_chain'])
        pos = row['pos']

        res = align_pair(wt_p, mut_p, wt_c, mut_c, pos, parser)
        res['pair_id'] = pair_id
        res['tier'] = tier
        res['mutation_key'] = row.get('mutation_key', '')
        res['wt_pdb'] = row['wt_pdb']
        res['mut_pdb'] = row['mut_pdb']
        res['wt_chain'] = wt_c
        res['mut_chain'] = mut_c
        res['pos'] = str(pos)
        res['wt_aa'] = row['wt_aa']
        res['mut_aa'] = row['mut_aa']
        res['software'] = row['software']
        res['experimental_flag'] = row['experimental_flag']
        alignment_records.append(res)

        if (idx + 1) % 250 == 0 or (idx + 1) == total:
            log(f"  Processed {idx + 1}/{total} pairs ({ (idx+1)/total*100:.1f}%)")

    df_align = pd.DataFrame(alignment_records)

    # Cast object columns to str
    for col in df_align.select_dtypes(include=['object', 'string']).columns:
        df_align[col] = df_align[col].fillna('').astype(str)

    out_file = Path("data/structural/structural_alignment_results.parquet")
    df_align.to_parquet(out_file, index=False)
    log(f"\n[SAVED] Saved structural alignment results to {out_file}")

    # Summary
    succ = df_align[df_align['alignment_status'] == 'SUCCESS']
    log(f"\nAlignment Summary:")
    log(f"  Total pairs: {len(df_align)}")
    log(f"  Successful:  {len(succ)} ({len(succ)/len(df_align)*100:.1f}%)")
    for t, grp in df_align.groupby('tier'):
        s_grp = grp[grp['alignment_status'] == 'SUCCESS']
        log(f"    {t}: {len(s_grp)} / {len(grp)} ({len(s_grp)/len(grp)*100:.1f}%) | Mean RMSD: {s_grp['global_bb_rmsd'].mean():.3f} Å")

    rep_path = Path("reports/structural/04_target_generation.txt")
    rep_path.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved report to {rep_path}")

if __name__ == "__main__":
    main()
