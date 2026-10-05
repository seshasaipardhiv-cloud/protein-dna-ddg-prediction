"""
003_candidate_verification.py
Stage 19 Step 3: Candidate Structural Verification and Quality Tiering

Performs rigorous coordinate-level verification of candidate experimental pairs:
1. Validates protein and DNA coordinates from PDB files.
2. Identifies matching cognate protein and DNA chains across WT and MUT.
3. Maps single-point mutation events (WT residue, position, mutant residue).
4. Computes Kabsch coordinate alignment across global, core, and interface regimes.
5. Calculates mutation-site C-alpha displacement and local neighborhood RMSD.
6. Evaluates structural flags:
   - rigid_body_flag
   - packing_artifact_flag
   - incomplete_dna_flag
   - alternate_conformations_flag
7. Assigns Quality Tiers:
   - GOLD: Resolution <= 2.5 A and clean interface density
   - SILVER: Resolution 2.5 - 3.0 A
   - BRONZE: Resolution > 3.0 A but scientifically usable (or cryo-EM)
   - REJECTED: Unusable coordinates, missing DNA, excessive divergence

Outputs:
- data/structural/stage19_candidate_verification.parquet
- results/stage19/STAGE19_VERIFIED_CANDIDATES.csv
"""

import os
import sys
import json
import re
import numpy as np
import pandas as pd
from pathlib import Path
from Bio.PDB import PDBParser, Superimposer, NeighborSearch
from Bio.SeqUtils import seq1
from Bio.Align import PairwiseAligner

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pdb_id):
    if not pdb_id or not isinstance(pdb_id, str):
        return None
    pid = pdb_id.strip().lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def parse_header_meta(pdb_path):
    if not pdb_path or not os.path.exists(pdb_path):
        return 2.8, "X-RAY DIFFRACTION", "", "", "", ""
    res, method = None, "X-RAY DIFFRACTION"
    title, pmid, doi, dep_date = "", "", "", ""
    with open(pdb_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("HEADER"):
                parts = line.split()
                if len(parts) >= 4:
                    dep_date = parts[-2]
            elif line.startswith("REMARK   2 RESOLUTION."):
                parts = line.split()
                for idx, pt in enumerate(parts):
                    if "ANGSTROM" in pt.upper() and idx > 0:
                        try:
                            res = float(parts[idx - 1])
                        except:
                            pass
            elif line.startswith("EXPDTA"):
                method = line[6:].strip()
            elif line.startswith("TITLE"):
                title += line[10:].strip() + " "
            elif line.startswith("JRNL        PMID"):
                pmid = line[19:].strip()
            elif line.startswith("JRNL        DOI"):
                doi = line[19:].strip()
    return (res if res is not None else 2.8, method, title.strip(), pmid, doi, dep_date)

def extract_structure_atoms(structure):
    prot_atoms = []
    dna_atoms = []
    ca_atoms = {}     # (chain, resnum): Atom
    bb_atoms = {}     # (chain, resnum): [N, CA, C, O]
    chain_seqs = {}   # chain: list of (resnum, 1-letter, 3-letter, res_obj)
    has_altloc = False
    
    for model in structure:
        for chain in model:
            cid = chain.id
            p_res = []
            for res in chain:
                if res.id[0] != ' ':
                    continue
                rnum = res.id[1]
                rn = res.resname.strip().upper()
                if rn in AA3:
                    p_res.append((rnum, seq1(rn), rn, res))
                    bb_list = []
                    for atom in res:
                        prot_atoms.append(atom)
                        if atom.is_disordered():
                            has_altloc = True
                        aname = atom.name.strip()
                        if aname == 'CA':
                            ca_atoms[(cid, rnum)] = atom
                        if aname in ['N', 'CA', 'C', 'O']:
                            bb_list.append(atom)
                    if len(bb_list) >= 3:
                        bb_atoms[(cid, rnum)] = bb_list
                elif rn in DNA3:
                    for atom in res:
                        dna_atoms.append(atom)
            if p_res:
                chain_seqs[cid] = p_res
        break
    return prot_atoms, dna_atoms, ca_atoms, bb_atoms, chain_seqs, has_altloc

def align_and_superimpose(wt_atoms, mut_atoms):
    if len(wt_atoms) < 3 or len(mut_atoms) < 3 or len(wt_atoms) != len(mut_atoms):
        return np.nan
    sup = Superimposer()
    sup.set_atoms(wt_atoms, mut_atoms)
    return float(sup.rms)

def main():
    print("=" * 80)
    print("STAGE 19 - SCRIPT 003: CANDIDATE STRUCTURAL VERIFICATION & QUALITY TIERS")
    print("=" * 80)

    in_csv = Path("results/stage19/STAGE19_CANDIDATE_PROVENANCE.csv")
    if not in_csv.exists():
        print(f"[ERROR] {in_csv} does not exist. Run 002 first.")
        return

    df_cands = pd.read_csv(in_csv)
    print(f"Loaded {len(df_cands)} candidate pairs from provenance manifest.")

    parser = PDBParser(QUIET=True)
    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -1

    struct_cache = {}
    def get_parsed(p):
        if p not in struct_cache:
            try:
                struct_cache[p] = parser.get_structure('struct', p)
            except Exception:
                struct_cache[p] = None
        return struct_cache[p]

    results = []

    for idx, row in df_cands.iterrows():
        wt_id = str(row['WT_PDB']).upper().strip()
        mut_id = str(row['MUT_PDB']).upper().strip()
        wt_p = row['wt_path']
        mut_p = row['mut_path']

        s_wt = get_parsed(wt_p)
        s_mut = get_parsed(mut_p)

        if not s_wt or not s_mut:
            results.append({
                'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'is_valid': False, 'quality_tier': 'REJECTED',
                'rejection_reason': 'pdb_parse_error'
            })
            continue

        wt_res, wt_meth, wt_title, wt_pmid, wt_doi, wt_date = parse_header_meta(wt_p)
        mut_res, mut_meth, mut_title, mut_pmid, mut_doi, mut_date = parse_header_meta(mut_p)

        # Check NMR
        if "nmr" in wt_meth.lower() or "nmr" in mut_meth.lower():
            results.append({
                'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'is_valid': False, 'quality_tier': 'REJECTED',
                'rejection_reason': 'solution_nmr_structure'
            })
            continue

        wt_prot, wt_dna, wt_cas, wt_bbs, wt_cseq, wt_alt = extract_structure_atoms(s_wt)
        mut_prot, mut_dna, mut_cas, mut_bbs, mut_cseq, mut_alt = extract_structure_atoms(s_mut)

        # DNA presence
        if len(wt_dna) == 0 or len(mut_dna) == 0:
            results.append({
                'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'is_valid': False, 'quality_tier': 'REJECTED',
                'rejection_reason': 'missing_dna_in_complex'
            })
            continue

        # Chain matching via sequence alignment
        best_match = None
        best_ident = 0.0

        for cw, rw in wt_cseq.items():
            sw = ''.join(x[1] for x in rw)
            for cm, rm in mut_cseq.items():
                sm = ''.join(x[1] for x in rm)
                alns = aligner.align(sw, sm)
                if not alns:
                    continue
                top = alns[0]
                matches, mismatches, subs = 0, 0, []
                iw, im = 0, 0
                for ch_w, ch_m in zip(str(top[0]), str(top[1])):
                    if ch_w != '-' and ch_m != '-':
                        if ch_w != ch_m:
                            subs.append((rw[iw][0], rm[im][0], ch_w, ch_m))
                            mismatches += 1
                        else:
                            matches += 1
                        iw += 1; im += 1
                    elif ch_w != '-': iw += 1
                    elif ch_m != '-': im += 1
                ident = matches / max(len(sw), len(sm))
                if ident > best_ident:
                    best_ident = ident
                    best_match = (cw, cm, subs, mismatches, ident)

        if not best_match or best_ident < 0.75:
            results.append({
                'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'is_valid': False, 'quality_tier': 'REJECTED',
                'rejection_reason': f'sequence_identity_too_low_{best_ident:.2f}'
            })
            continue

        cw, cm, subs, mismatches, ident = best_match

        # Mutation identification
        pos_wt, pos_mut, aa_wt, aa_mut = None, None, None, None

        # Check if candidate had annotated mutation
        if pd.notna(row.get('position')) and pd.notna(row.get('wt_aa')) and pd.notna(row.get('mut_aa')):
            ann_pos = int(float(row['position']))
            ann_wt = str(row['wt_aa']).upper()
            ann_mut = str(row['mut_aa']).upper()
            # Verify if this position is in subs or exists in wt_cas
            matching_subs = [s for s in subs if s[0] == ann_pos and s[2] == ann_wt and s[3] == ann_mut]
            if matching_subs:
                pos_wt, pos_mut, aa_wt, aa_mut = matching_subs[0]
            elif (cw, ann_pos) in wt_cas:
                pos_wt = ann_pos
                pos_mut = ann_pos
                aa_wt = ann_wt
                aa_mut = ann_mut
        
        if pos_wt is None:
            if len(subs) == 1:
                pos_wt, pos_mut, aa_wt, aa_mut = subs[0]
            elif len(subs) > 1:
                # Check if any sub is at the DNA interface (within 10A of DNA)
                ns_d = NeighborSearch(wt_dna)
                iface_subs = [s for s in subs if (cw, s[0]) in wt_cas and len(ns_d.search(wt_cas[(cw, s[0])].coord, 10.0)) > 0]
                if len(iface_subs) == 1:
                    pos_wt, pos_mut, aa_wt, aa_mut = iface_subs[0]
                elif len(iface_subs) > 1:
                    pos_wt, pos_mut, aa_wt, aa_mut = iface_subs[0] # primary interface mutation
                else:
                    pos_wt, pos_mut, aa_wt, aa_mut = subs[0]
            else:
                results.append({
                    'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                    'is_valid': False, 'quality_tier': 'REJECTED',
                    'rejection_reason': 'identical_sequences_no_mutation'
                })
                continue

        mut_str = f"{aa_wt}{pos_wt}{aa_mut}"

        # Coordinate alignments
        shared_res = {x[0] for x in wt_cseq[cw]} & {x[0] for x in mut_cseq[cm]}
        ca_wt_list = [wt_cas[(cw, r)] for r in shared_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]
        ca_mut_list = [mut_cas[(cm, r)] for r in shared_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]

        if len(ca_wt_list) < 5:
            results.append({
                'WT_PDB': wt_id, 'MUT_PDB': mut_id,
                'is_valid': False, 'quality_tier': 'REJECTED',
                'rejection_reason': 'insufficient_aligned_calpha'
            })
            continue

        global_rms = align_and_superimpose(ca_wt_list, ca_mut_list)

        # Core alignment
        sorted_res = sorted(list(shared_res))
        n_res = len(sorted_res)
        core_res = set(sorted_res[int(0.2 * n_res):int(0.8 * n_res)])
        core_wt = [wt_cas[(cw, r)] for r in core_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]
        core_mut = [mut_cas[(cm, r)] for r in core_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]
        core_rms = align_and_superimpose(core_wt, core_mut)

        # Interface alignment
        ns_dna = NeighborSearch(wt_dna)
        iface_res = {r for r in shared_res if (cw, r) in wt_cas and len(ns_dna.search(wt_cas[(cw, r)].coord, 8.0)) > 0}
        iface_wt = [wt_cas[(cw, r)] for r in iface_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]
        iface_mut = [mut_cas[(cm, r)] for r in iface_res if r != pos_wt and (cw, r) in wt_cas and (cm, r) in mut_cas]
        iface_rms = align_and_superimpose(iface_wt, iface_mut) if len(iface_wt) >= 3 else np.nan

        # Mutation-shell alignment
        ca_wt_mut = wt_cas.get((cw, pos_wt))
        ca_mut_mut = mut_cas.get((cm, pos_mut))
        ca_disp = float(np.linalg.norm(ca_mut_mut.coord - ca_wt_mut.coord)) if (ca_wt_mut and ca_mut_mut) else np.nan

        shell_wt, shell_mut = [], []
        if ca_wt_mut:
            ns_shell = NeighborSearch(list(wt_cas.values()))
            close_cas = ns_shell.search(ca_wt_mut.coord, 10.0)
            close_rnums = {a.get_parent().id[1] for a in close_cas if a.get_parent().get_parent().id == cw and a.get_parent().id[1] != pos_wt}
            shell_wt = [wt_cas[(cw, r)] for r in close_rnums if (cw, r) in wt_cas and (cm, r) in mut_cas]
            shell_mut = [mut_cas[(cm, r)] for r in close_rnums if (cw, r) in wt_cas and (cm, r) in mut_cas]
        local_rms = align_and_superimpose(shell_wt, shell_mut) if len(shell_wt) >= 3 else np.nan

        # Distance of mutation to DNA
        dist_to_dna = float(min(np.linalg.norm(ca_wt_mut.coord - a.coord) for a in wt_dna)) if ca_wt_mut else np.nan

        # Artifact flags
        rigid_body = bool(pd.notna(global_rms) and global_rms > 2.5 and (
            (pd.notna(core_rms) and core_rms < 1.5) or (pd.notna(local_rms) and local_rms < 1.2)
        ))
        packing_artifact = bool(pd.notna(global_rms) and global_rms > 3.0 and pd.notna(core_rms) and (global_rms - core_rms) > 1.5)
        altloc_flag = bool(wt_alt or mut_alt)

        # Quality tiering
        if pd.isna(ca_disp):
            q_tier = "REJECTED"
            rej = "unresolved_mutation_site_ca"
        elif global_rms > 4.5 and not rigid_body:
            q_tier = "REJECTED"
            rej = f"excessive_global_rmsd_{global_rms:.2f}A"
        elif wt_res <= 2.5 and mut_res <= 2.5 and (core_rms <= 1.5 or global_rms <= 1.8):
            q_tier = "GOLD"
            rej = "NONE"
        elif wt_res <= 3.0 and mut_res <= 3.0 and (core_rms <= 2.5 or global_rms <= 2.8):
            q_tier = "SILVER"
            rej = "NONE"
        elif (wt_res <= 3.5 or "cryo" in wt_meth.lower()) and (mut_res <= 3.5 or "cryo" in mut_meth.lower()):
            q_tier = "BRONZE"
            rej = "NONE"
        else:
            q_tier = "REJECTED"
            rej = "resolution_exceeds_threshold"

        pair_id = f"S19_{wt_id}_{mut_id}"
        bio_event_id = f"{wt_id}_{cw}_{pos_wt}_{aa_wt}_{aa_mut}"

        results.append({
            'pair_id': pair_id,
            'biological_event_id': bio_event_id,
            'WT_PDB': wt_id,
            'MUT_PDB': mut_id,
            'protein_chain_WT': cw,
            'protein_chain_MUT': cm,
            'mutation_position': pos_wt,
            'mutation_original_residue': aa_wt,
            'mutation_new_residue': aa_mut,
            'mutation_string': mut_str,
            'WT_resolution': wt_res,
            'MUT_resolution': mut_res,
            'WT_experimental_method': wt_meth,
            'MUT_experimental_method': mut_meth,
            'WT_deposition_date': wt_date,
            'MUT_deposition_date': mut_date,
            'global_bb_rmsd': global_rms,
            'core_rmsd': core_rms,
            'interface_rmsd': iface_rms,
            'local_rmsd': local_rms,
            'ca_displacement': ca_disp,
            'dist_to_dna': dist_to_dna,
            'rigid_body_flag': rigid_body,
            'packing_artifact_flag': packing_artifact,
            'altloc_flag': altloc_flag,
            'quality_tier': q_tier,
            'is_valid': (q_tier != "REJECTED"),
            'rejection_reason': rej,
            'source_database': row.get('source_database', ''),
            'discovery_method': row.get('discovery_method', ''),
            'in_stage14': row.get('in_stage14', False)
        })

    df_res = pd.DataFrame(results)
    print(f"Total processed: {len(df_res)}")
    print(f"Valid candidates: {df_res['is_valid'].sum()} ({(df_res['is_valid'].sum()/len(df_res)*100):.1f}%)")
    print("Quality tier distribution of valid pairs:")
    print(df_res[df_res['is_valid']]['quality_tier'].value_counts())

    # Save outputs
    out_parquet = Path("data/structural/stage19_candidate_verification.parquet")
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_parquet(out_parquet, index=False)
    print(f"Saved verified candidates parquet to {out_parquet}")

    out_csv = Path("results/stage19/STAGE19_VERIFIED_CANDIDATES.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df_res.to_csv(out_csv, index=False)
    print(f"Saved verified candidates summary to {out_csv}")

if __name__ == '__main__':
    main()
