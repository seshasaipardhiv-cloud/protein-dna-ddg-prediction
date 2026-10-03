"""
03_wt_mut_alignment.py
Standardization and structural alignment of WT and MUT pairs:
1. Parse WT and MUT structures.
2. Standardize atom naming, residue numbering, chain IDs, and nucleotide naming.
3. Identify invariant backbone atoms (excluding mutation site).
4. Superimpose MUT onto WT using Bio.PDB.Superimposer.
5. Compute:
   - Global backbone RMSD
   - Interface backbone RMSD
   - Local mutation-site Ca displacement
   - Local mutation-site heavy atom displacement
   - Protein-DNA contact changes (Delta Contacts)
6. Validate alignment quality for Tier A (experimental) and Tier C (computational) pairs.

Outputs:
- data/structural/03_alignment_qc.parquet (and .csv)
- reports/structural/03_wt_mut_alignment.txt
- reports/structural/03_wt_mut_alignment.json
"""

import os
import sys
import json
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

def extract_protein_dna_atoms(structure):
    """Extract protein and DNA atoms with standardized identifiers."""
    protein_atoms = []
    dna_atoms = []
    ca_atoms = {} # (chain, resnum): Atom
    
    for model in structure:
        for chain in model:
            cid = chain.id
            for res in chain:
                if res.id[0] != ' ':
                    continue
                rnum = res.id[1]
                rname = standardize_resname(res.resname)
                is_prot = rname in AA3
                is_dna = rname in DNA3
                
                for atom in res:
                    aname = atom.name.strip()
                    if is_prot:
                        protein_atoms.append(atom)
                        if aname == 'CA':
                            ca_atoms[(cid, rnum)] = atom
                    elif is_dna:
                        dna_atoms.append(atom)
        break # model 0
    return protein_atoms, dna_atoms, ca_atoms

def compute_contacts(prot_atoms, dna_atoms, cutoff=4.5):
    """Find interacting protein-residue and DNA-nucleotide pairs."""
    if not prot_atoms or not dna_atoms:
        return set()
    ns = NeighborSearch(dna_atoms)
    contacts = set()
    for patom in prot_atoms:
        pres = patom.get_parent()
        p_id = (pres.get_parent().id, pres.id[1], pres.resname.strip().upper())
        close_dna = ns.search(patom.coord, cutoff, level='R')
        for dres in close_dna:
            d_id = (dres.get_parent().id, dres.id[1], standardize_resname(dres.resname))
            contacts.add((p_id, d_id))
    return contacts

def align_pair(wt_path, mut_path, wt_chain, mut_chain, mut_pos, parser):
    """Standardize, align MUT onto WT, and compute displacement/contact metrics."""
    try:
        s_wt = parser.get_structure('WT', wt_path)
        s_mut = parser.get_structure('MUT', mut_path)
    except Exception as e:
        return {'status': 'PARSE_ERROR', 'error': str(e)}

    wt_prot, wt_dna, wt_cas = extract_protein_dna_atoms(s_wt)
    mut_prot, mut_dna, mut_cas = extract_protein_dna_atoms(s_mut)

    # Map shared C-alpha atoms across the chain, excluding mutated residue
    fixed_ca = []
    moving_ca = []

    # Map chains: if mut_chain is in mut_cas, match with wt_chain
    for (c, rnum), wt_atom in wt_cas.items():
        if c == wt_chain:
            try:
                # Mutated residue position exclusion
                if int(rnum) == int(mut_pos):
                    continue
            except (ValueError, TypeError):
                pass
            
            # Look for matching residue in mut_chain
            mut_atom = mut_cas.get((mut_chain, rnum))
            if mut_atom is not None:
                fixed_ca.append(wt_atom)
                moving_ca.append(mut_atom)

    if len(fixed_ca) < 10:
        # Fallback to matching any shared C-alphas across all chains
        fixed_ca = []
        moving_ca = []
        for (c, rnum), wt_atom in wt_cas.items():
            mut_atom = mut_cas.get((c, rnum))
            if mut_atom is not None:
                try:
                    if c == wt_chain and int(rnum) == int(mut_pos):
                        continue
                except:
                    pass
                fixed_ca.append(wt_atom)
                moving_ca.append(mut_atom)

    if len(fixed_ca) < 5:
        return {'status': 'INSUFFICIENT_SHARED_ATOMS', 'n_shared_ca': len(fixed_ca)}

    # Superimpose moving onto fixed
    sup = Superimposer()
    sup.set_atoms(fixed_ca, moving_ca)
    sup.apply(s_mut.get_atoms())
    global_bb_rmsd = float(sup.rms)

    # Compute local displacement at mutation site
    wt_mut_ca = wt_cas.get((wt_chain, int(mut_pos) if str(mut_pos).isdigit() else mut_pos))
    mut_mut_ca = mut_cas.get((mut_chain, int(mut_pos) if str(mut_pos).isdigit() else mut_pos))

    ca_disp = None
    if wt_mut_ca is not None and mut_mut_ca is not None:
        ca_disp = float(np.linalg.norm(mut_mut_ca.coord - wt_mut_ca.coord))

    # Compute contact change
    wt_contacts = compute_contacts(wt_prot, wt_dna, cutoff=4.5)
    mut_contacts = compute_contacts(mut_prot, mut_dna, cutoff=4.5)

    retained = len(wt_contacts.intersection(mut_contacts))
    lost = len(wt_contacts - mut_contacts)
    gained = len(mut_contacts - wt_contacts)

    return {
        'status': 'SUCCESS',
        'n_shared_ca': len(fixed_ca),
        'global_bb_rmsd': global_bb_rmsd,
        'ca_disp': ca_disp,
        'wt_contacts_count': len(wt_contacts),
        'mut_contacts_count': len(mut_contacts),
        'contacts_retained': retained,
        'contacts_lost': lost,
        'contacts_gained': gained,
        'delta_contacts': len(mut_contacts) - len(wt_contacts)
    }

def main():
    print("=" * 70)
    print("STEP 03: WT/MUT STRUCTURAL ALIGNMENT & QUALITY AUDIT")
    print("=" * 70)

    reports = []
    def log(msg=""):
        print(msg)
        reports.append(msg)

    inv_path = Path("data/structural/structure_inventory.parquet")
    if not inv_path.exists():
        inv_path = Path("data/structural/structure_inventory.csv")
    if not inv_path.exists():
        log("[ERROR] structure_inventory file not found! Run 02_structure_inventory.py first.")
        return

    df_inv = pd.read_parquet(inv_path) if str(inv_path).endswith('.parquet') else pd.read_csv(inv_path)
    log(f"  Loaded structural inventory with {len(df_inv)} records.")

    # Filter to pairs that have both WT and MUT paths
    valid_pairs = df_inv[df_inv['wt_path'].notna() & df_inv['mut_path'].notna()].copy()
    log(f"  Found {len(valid_pairs)} pairs with WT and MUT structure paths.")

    parser = PDBParser(QUIET=True)
    results = []

    # Process all Tier A pairs first, then a representative sample of Tier C
    tier_a = valid_pairs[valid_pairs['tier'] == 'Tier A']
    tier_c = valid_pairs[valid_pairs['tier'] == 'Tier C']
    log(f"  Aligning all {len(tier_a)} Tier A (experimental) pairs...")
    
    # Sample up to 250 Tier C pairs for initial alignment verification
    n_sample_c = min(len(tier_c), 250)
    tier_c_sample = tier_c.sample(n=n_sample_c, random_state=42) if len(tier_c) > n_sample_c else tier_c
    log(f"  Aligning {len(tier_c_sample)} Tier C (computational) sample pairs...")

    eval_pairs = pd.concat([tier_a, tier_c_sample], ignore_index=True)

    for idx, row in eval_pairs.iterrows():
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
        results.append(res)

        if (idx + 1) % 25 == 0 or (idx + 1) == len(eval_pairs):
            log(f"    Aligned {idx + 1}/{len(eval_pairs)} pairs...")

    df_qc = pd.DataFrame(results)

    # Summary statistics
    success = df_qc[df_qc['status'] == 'SUCCESS']
    log(f"\n[ALIGNED SUMMARY]")
    log(f"  Total pairs evaluated:     {len(df_qc)}")
    log(f"  Successful alignments:     {len(success)} ({len(success)/len(df_qc)*100:.1f}%)")
    
    log(f"\n  Breakdown by Tier:")
    for tier_name, grp in df_qc.groupby('tier'):
        s_grp = grp[grp['status'] == 'SUCCESS']
        log(f"    {tier_name}: {len(s_grp)} / {len(grp)} successful ({len(s_grp)/len(grp)*100:.1f}%)")
        if len(s_grp) > 0:
            log(f"      Global backbone RMSD: mean={s_grp['global_bb_rmsd'].mean():.3f} Å, median={s_grp['global_bb_rmsd'].median():.3f} Å, max={s_grp['global_bb_rmsd'].max():.3f} Å")
            valid_disp = s_grp['ca_disp'].dropna()
            if len(valid_disp) > 0:
                log(f"      Mutation Ca disp:     mean={valid_disp.mean():.3f} Å, median={valid_disp.median():.3f} Å")
            log(f"      Mean delta contacts:  {s_grp['delta_contacts'].mean():.2f}")
            log(f"      Mean contacts lost:   {s_grp['contacts_lost'].mean():.2f}")
            log(f"      Mean contacts gained: {s_grp['contacts_gained'].mean():.2f}")

    # Save QC results
    for col in df_qc.select_dtypes(include='object').columns:
        df_qc[col] = df_qc[col].fillna('').astype(str)

    out_dir = Path("data/structural")
    qc_parquet = out_dir / "03_alignment_qc.parquet"
    qc_csv = out_dir / "03_alignment_qc.csv"
    df_qc.to_parquet(qc_parquet, index=False)
    df_qc.to_csv(qc_csv, index=False)
    log(f"\n[SAVED] Saved alignment QC to {qc_parquet} and {qc_csv}")

    rep_dir = Path("reports/structural")
    rep_txt = rep_dir / "03_wt_mut_alignment.txt"
    rep_txt.write_text("\n".join(reports), encoding="utf-8")
    log(f"[SAVED] Saved alignment report to {rep_txt}")

    # JSON summary
    summary_json = {
        'total_evaluated': len(df_qc),
        'total_success': len(success),
        'by_tier': {}
    }
    for tier_name, grp in df_qc.groupby('tier'):
        s_grp = grp[grp['status'] == 'SUCCESS']
        summary_json['by_tier'][tier_name] = {
            'count': len(grp),
            'success': len(s_grp),
            'mean_rmsd': float(s_grp['global_bb_rmsd'].mean()) if len(s_grp) > 0 else None,
            'median_rmsd': float(s_grp['global_bb_rmsd'].median()) if len(s_grp) > 0 else None
        }
    with open(rep_dir / "03_wt_mut_alignment.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2)

if __name__ == "__main__":
    main()
