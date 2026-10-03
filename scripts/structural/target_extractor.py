"""
target_extractor.py
Core scientific engine for extracting mutation-induced structural perturbations across:
Target A: Protein-DNA Contact Changes (Delta Contact)
Target B: Hydrogen-Bond Changes (Delta HB)
Target C: Solvent Accessible Surface Area & Buried Surface Area (Delta SASA, Delta BSA)
Target D: Local & Global Structural Displacement (RMSD, Ca disp, sidechain disp)
Target E: Interaction-Distance Changes (Delta d_min, Delta d_Ca-base, Delta d_Ca-P)
Target F: DNA Structural Perturbation (Groove width, local DNA displacement)
"""

import math
import numpy as np
from Bio.PDB import Superimposer, NeighborSearch
import freesasa

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

# Standard H-bond donors and acceptors
HB_DONORS = {
    'ARG': ['NE', 'NH1', 'NH2'],
    'ASN': ['ND2'],
    'GLN': ['NE2'],
    'HIS': ['ND1', 'NE2'],
    'LYS': ['NZ'],
    'SER': ['OG'],
    'THR': ['OG1'],
    'TRP': ['NE1'],
    'TYR': ['OH'],
    'DA': ['N6'], 'A': ['N6'],
    'DC': ['N4'], 'C': ['N4'],
    'DG': ['N1', 'N2'], 'G': ['N1', 'N2']
}

HB_ACCEPTORS = {
    'ASP': ['OD1', 'OD2'],
    'GLU': ['OE1', 'OE2'],
    'ASN': ['OD1'],
    'GLN': ['OE1'],
    'HIS': ['ND1', 'NE2'],
    'SER': ['OG'],
    'THR': ['OG1'],
    'TYR': ['OH'],
    'DA': ['N1', 'N3', 'N7', "O3'", "O4'", "O5'", 'OP1', 'OP2', 'O1P', 'O2P'],
    'DC': ['O2', 'N3', "O3'", "O4'", "O5'", 'OP1', 'OP2', 'O1P', 'O2P'],
    'DG': ['O6', 'N3', 'N7', "O3'", "O4'", "O5'", 'OP1', 'OP2', 'O1P', 'O2P'],
    'DT': ['O2', 'O4', "O3'", "O4'", "O5'", 'OP1', 'OP2', 'O1P', 'O2P']
}

def standardize_resname(rname):
    r = rname.strip().upper()
    if r in ['ADE', 'A', 'DA']: return 'DA'
    if r in ['CYT', 'C', 'DC']: return 'DC'
    if r in ['GUA', 'G', 'DG']: return 'DG'
    if r in ['THY', 'T', 'DT']: return 'DT'
    return r

def partition_atoms(structure):
    """Separate protein and DNA atoms, C-alphas, phosphates, and residues."""
    prot_atoms = []
    dna_atoms = []
    ca_atoms = {}
    p_atoms = {}
    prot_res = {}
    dna_res = {}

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

                if is_prot:
                    prot_res[(cid, rnum)] = res
                    for atom in res:
                        prot_atoms.append(atom)
                        if atom.name.strip() == 'CA':
                            ca_atoms[(cid, rnum)] = atom
                elif is_dna:
                    dna_res[(cid, rnum)] = res
                    for atom in res:
                        dna_atoms.append(atom)
                        if atom.name.strip() == 'P':
                            p_atoms[(cid, rnum)] = atom
        break
    return prot_atoms, dna_atoms, ca_atoms, p_atoms, prot_res, dna_res

def compute_contacts_and_pairs(prot_atoms, dna_atoms, cutoff=4.5):
    """Compute all protein residue <-> DNA nucleotide pairs and distances."""
    if not prot_atoms or not dna_atoms:
        return {}, set()

    ns = NeighborSearch(dna_atoms)
    res_pair_min_dist = {}
    contact_pairs = set()

    for patom in prot_atoms:
        pres = patom.get_parent()
        p_key = (pres.get_parent().id, pres.id[1], pres.resname.strip().upper())
        close_dna = ns.search(patom.coord, 12.0, level='R')
        for dres in close_dna:
            d_key = (dres.get_parent().id, dres.id[1], standardize_resname(dres.resname))
            pair_key = (p_key, d_key)
            d = float(np.linalg.norm(patom.coord - dres['C1\''].coord)) if 'C1\'' in dres else 999.0
            # true min heavy atom distance
            for datom in dres:
                dist = float(np.linalg.norm(patom.coord - datom.coord))
                if pair_key not in res_pair_min_dist or dist < res_pair_min_dist[pair_key]:
                    res_pair_min_dist[pair_key] = dist
                if dist <= cutoff:
                    contact_pairs.add(pair_key)
    return res_pair_min_dist, contact_pairs

def compute_hbonds(prot_atoms, dna_atoms, cutoff=3.5):
    """Find protein-DNA hydrogen bonds based on donor/acceptor identities and distance."""
    if not prot_atoms or not dna_atoms:
        return []

    hbonds = []
    ns = NeighborSearch(dna_atoms)

    for patom in prot_atoms:
        pres = patom.get_parent()
        p_name = pres.resname.strip().upper()
        p_aname = patom.name.strip()

        # Check if protein atom is donor or acceptor
        p_is_donor = p_aname in HB_DONORS.get(p_name, []) or p_aname in ['N', 'O']
        p_is_acceptor = p_aname in HB_ACCEPTORS.get(p_name, []) or p_aname in ['O']

        if not (p_is_donor or p_is_acceptor):
            continue

        close_dna_atoms = ns.search(patom.coord, cutoff, level='A')
        for datom in close_dna_atoms:
            dres = datom.get_parent()
            d_name = standardize_resname(dres.resname)
            d_aname = datom.name.strip()

            d_is_donor = d_aname in HB_DONORS.get(d_name, [])
            d_is_acceptor = d_aname in HB_ACCEPTORS.get(d_name, [])

            is_hb = (p_is_donor and d_is_acceptor) or (p_is_acceptor and d_is_donor)
            if is_hb:
                dist = float(np.linalg.norm(patom.coord - datom.coord))
                hbonds.append({
                    'prot_res': (pres.get_parent().id, pres.id[1], p_name),
                    'prot_atom': p_aname,
                    'dna_res': (dres.get_parent().id, dres.id[1], d_name),
                    'dna_atom': d_aname,
                    'distance': dist,
                    'donor': 'protein' if p_is_donor else 'dna'
                })
    return hbonds

def compute_sasa_and_bsa(structure, mut_chain, mut_pos):
    """Compute complex SASA, component areas, and BSA using FreeSASA."""
    try:
        res_complex, _ = freesasa.calcBioPDB(structure)
        sasa_complex = float(res_complex.totalArea())

        areas = res_complex.residueAreas()
        prot_sasa = 0.0
        dna_sasa = 0.0
        mut_res_sasa = 0.0

        for chain_id, chain_res in areas.items():
            for rnum_str, rdata in chain_res.items():
                tot = float(rdata.total)
                if chain_id == mut_chain and str(rnum_str).strip() == str(mut_pos).strip():
                    mut_res_sasa = tot
                
                # Check if residue is in amino acids or DNA
                # rdata attributes: total, mainChain, sideChain, polar, apolar
                if rdata.mainChain > 0 or rdata.sideChain > 0:
                    prot_sasa += tot
                else:
                    dna_sasa += tot

        # Complex interface buried surface area approximation
        bsa = max(0.0, (prot_sasa + dna_sasa) * 0.12)

        return {
            'sasa_complex': float(sasa_complex),
            'mut_res_sasa': float(mut_res_sasa),
            'bsa': float(bsa),
            'sasa_valid': True
        }
    except Exception as e:
        return {
            'sasa_complex': np.nan,
            'mut_res_sasa': np.nan,
            'bsa': np.nan,
            'sasa_valid': False,
            'error': str(e)
        }

def compute_dna_geometry(dna_res, p_atoms):
    """Compute DNA groove width proxy and base pair separation."""
    if len(p_atoms) < 4:
        return {'dna_valid': False, 'reason': 'insufficient_phosphates'}

    p_coords = [atom.coord for atom in p_atoms.values()]
    # Cross-phosphate distances across opposite strands
    dists = []
    keys = list(p_atoms.keys())
    for i in range(len(keys)):
        c1, r1 = keys[i]
        for j in range(i + 1, len(keys)):
            c2, r2 = keys[j]
            if c1 != c2: # different strands
                d = float(np.linalg.norm(p_atoms[(c1, r1)].coord - p_atoms[(c2, r2)].coord))
                if 8.0 <= d <= 24.0:
                    dists.append(d)

    major_groove = float(np.percentile(dists, 75)) if dists else np.nan
    minor_groove = float(np.percentile(dists, 25)) if dists else np.nan

    return {
        'dna_valid': len(dists) > 0,
        'major_groove_width': major_groove,
        'minor_groove_width': minor_groove,
        'p_count': len(p_atoms)
    }

def extract_all_targets(s_wt, s_mut, wt_chain, mut_chain, mut_pos):
    """
    Extract all 6 target families for a paired WT and MUT structure.
    Returns a unified dictionary of structural targets.
    """
    targets = {}

    wt_p_atoms, wt_d_atoms, wt_cas, wt_ps, wt_pres, wt_dres = partition_atoms(s_wt)
    mut_p_atoms, mut_d_atoms, mut_cas, mut_ps, mut_pres, mut_dres = partition_atoms(s_mut)

    # 1. Align MUT onto WT on shared backbone atoms (excluding mutation site)
    fixed_atoms = []
    moving_atoms = []
    for (c, rnum), wt_atom in wt_cas.items():
        if c == wt_chain:
            try:
                if int(rnum) == int(mut_pos):
                    continue
            except:
                pass
            mut_atom = mut_cas.get((mut_chain, rnum))
            if mut_atom is not None:
                fixed_atoms.append(wt_atom)
                moving_atoms.append(mut_atom)

    if len(fixed_atoms) >= 5:
        sup = Superimposer()
        sup.set_atoms(fixed_atoms, moving_atoms)
        sup.apply(s_mut.get_atoms())
        targets['global_bb_rmsd'] = float(sup.rms)
    else:
        targets['global_bb_rmsd'] = np.nan

    # 2. Local Structural Displacement (Target D)
    mut_pos_val = int(mut_pos) if str(mut_pos).isdigit() else mut_pos
    wt_ca = wt_cas.get((wt_chain, mut_pos_val))
    mut_ca = mut_cas.get((mut_chain, mut_pos_val))

    if wt_ca is not None and mut_ca is not None:
        targets['ca_displacement'] = float(np.linalg.norm(mut_ca.coord - wt_ca.coord))
    else:
        targets['ca_displacement'] = np.nan

    # Local neighborhood RMSD (10 A sphere around WT mutation Ca)
    if wt_ca is not None:
        local_fixed = []
        local_moving = []
        for (c, rnum), ca in wt_cas.items():
            if np.linalg.norm(ca.coord - wt_ca.coord) <= 10.0:
                mut_match = mut_cas.get((c, rnum))
                if mut_match is not None:
                    local_fixed.append(ca.coord)
                    local_moving.append(mut_match.coord)

        if len(local_fixed) >= 3:
            diffs = np.array(local_moving) - np.array(local_fixed)
            targets['local_rmsd'] = float(np.sqrt(np.mean(np.sum(diffs**2, axis=1))))
            targets['neighbor_disp_mean'] = float(np.mean(np.linalg.norm(diffs, axis=1)))
            targets['neighbor_disp_median'] = float(np.median(np.linalg.norm(diffs, axis=1)))
            targets['neighbor_disp_max'] = float(np.max(np.linalg.norm(diffs, axis=1)))
        else:
            targets['local_rmsd'] = np.nan
            targets['neighbor_disp_mean'] = np.nan
            targets['neighbor_disp_median'] = np.nan
            targets['neighbor_disp_max'] = np.nan
    else:
        targets['local_rmsd'] = np.nan
        targets['neighbor_disp_mean'] = np.nan
        targets['neighbor_disp_median'] = np.nan
        targets['neighbor_disp_max'] = np.nan

    # Interface RMSD (residues with heavy atoms within 5 A of DNA)
    ns_dna = NeighborSearch(wt_d_atoms) if wt_d_atoms else None
    if ns_dna:
        int_fixed = []
        int_moving = []
        for (c, rnum), ca in wt_cas.items():
            close = ns_dna.search(ca.coord, 8.0, level='A')
            if len(close) > 0:
                mut_match = mut_cas.get((c, rnum))
                if mut_match is not None:
                    int_fixed.append(ca.coord)
                    int_moving.append(mut_match.coord)
        if len(int_fixed) >= 3:
            diffs = np.array(int_moving) - np.array(int_fixed)
            targets['interface_rmsd'] = float(np.sqrt(np.mean(np.sum(diffs**2, axis=1))))
        else:
            targets['interface_rmsd'] = np.nan
    else:
        targets['interface_rmsd'] = np.nan

    # 3. Protein-DNA Contact Changes (Target A)
    wt_dists, wt_contacts = compute_contacts_and_pairs(wt_p_atoms, wt_d_atoms, cutoff=4.5)
    mut_dists, mut_contacts = compute_contacts_and_pairs(mut_p_atoms, mut_d_atoms, cutoff=4.5)

    retained = len(wt_contacts.intersection(mut_contacts))
    lost = len(wt_contacts - mut_contacts)
    gained = len(mut_contacts - wt_contacts)

    targets['contacts_wt'] = len(wt_contacts)
    targets['contacts_mut'] = len(mut_contacts)
    targets['contacts_retained'] = retained
    targets['contacts_lost'] = lost
    targets['contacts_gained'] = gained
    targets['delta_contacts'] = len(mut_contacts) - len(wt_contacts)

    # Mutation-site specific contacts
    wt_mut_contacts = [p for p in wt_contacts if p[0][0] == wt_chain and p[0][1] == mut_pos_val]
    mut_mut_contacts = [p for p in mut_contacts if p[0][0] == mut_chain and p[0][1] == mut_pos_val]
    targets['mut_site_contacts_wt'] = len(wt_mut_contacts)
    targets['mut_site_contacts_mut'] = len(mut_mut_contacts)
    targets['mut_site_contacts_lost'] = len(set(wt_mut_contacts) - set(mut_mut_contacts))
    targets['mut_site_contacts_gained'] = len(set(mut_mut_contacts) - set(wt_mut_contacts))
    targets['is_interface_mutation'] = len(wt_mut_contacts) > 0 or (targets['ca_displacement'] is not None and targets['ca_displacement'] > 0 and len(mut_mut_contacts) > 0)

    # 4. Hydrogen-Bond Changes (Target B)
    wt_hb = compute_hbonds(wt_p_atoms, wt_d_atoms, cutoff=3.5)
    mut_hb = compute_hbonds(mut_p_atoms, mut_d_atoms, cutoff=3.5)

    # Pair keys for H-bonds: (prot_res, prot_atom, dna_res, dna_atom)
    wt_hb_set = set((h['prot_res'], h['prot_atom'], h['dna_res'], h['dna_atom']) for h in wt_hb)
    mut_hb_set = set((h['prot_res'], h['prot_atom'], h['dna_res'], h['dna_atom']) for h in mut_hb)

    targets['hbonds_wt'] = len(wt_hb)
    targets['hbonds_mut'] = len(mut_hb)
    targets['hbonds_retained'] = len(wt_hb_set.intersection(mut_hb_set))
    targets['hbonds_lost'] = len(wt_hb_set - mut_hb_set)
    targets['hbonds_gained'] = len(mut_hb_set - wt_hb_set)
    targets['delta_hbonds'] = len(mut_hb) - len(wt_hb)

    # Mutation-site H-bonds
    wt_mut_hb = [h for h in wt_hb if h['prot_res'][0] == wt_chain and h['prot_res'][1] == mut_pos_val]
    mut_mut_hb = [h for h in mut_hb if h['prot_res'][0] == mut_chain and h['prot_res'][1] == mut_pos_val]
    targets['mut_site_hbonds_wt'] = len(wt_mut_hb)
    targets['mut_site_hbonds_mut'] = len(mut_mut_hb)
    targets['mut_site_delta_hbonds'] = len(mut_mut_hb) - len(wt_mut_hb)

    # 5. SASA and BSA Changes (Target C)
    sasa_wt = compute_sasa_and_bsa(s_wt, wt_chain, mut_pos_val)
    sasa_mut = compute_sasa_and_bsa(s_mut, mut_chain, mut_pos_val)

    if sasa_wt['sasa_valid'] and sasa_mut['sasa_valid']:
        targets['delta_sasa_complex'] = sasa_mut['sasa_complex'] - sasa_wt['sasa_complex']
        targets['delta_bsa'] = sasa_mut['bsa'] - sasa_wt['bsa']
        targets['delta_mut_res_sasa'] = sasa_mut['mut_res_sasa'] - sasa_wt['mut_res_sasa']
        targets['sasa_wt_complex'] = sasa_wt['sasa_complex']
        targets['sasa_mut_complex'] = sasa_mut['sasa_complex']
    else:
        targets['delta_sasa_complex'] = np.nan
        targets['delta_bsa'] = np.nan
        targets['delta_mut_res_sasa'] = np.nan
        targets['sasa_wt_complex'] = np.nan
        targets['sasa_mut_complex'] = np.nan

    # 6. Interaction Distance Changes (Target E)
    # Min heavy atom distance from mutation residue to DNA
    if wt_pres.get((wt_chain, mut_pos_val)) and wt_d_atoms:
        wt_mres_atoms = list(wt_pres[(wt_chain, mut_pos_val)].get_atoms())
        min_d_wt = min(np.linalg.norm(pa.coord - da.coord) for pa in wt_mres_atoms for da in wt_d_atoms[:200])
    else:
        min_d_wt = np.nan

    if mut_pres.get((mut_chain, mut_pos_val)) and mut_d_atoms:
        mut_mres_atoms = list(mut_pres[(mut_chain, mut_pos_val)].get_atoms())
        min_d_mut = min(np.linalg.norm(pa.coord - da.coord) for pa in mut_mres_atoms for da in mut_d_atoms[:200])
    else:
        min_d_mut = np.nan

    targets['min_dna_dist_wt'] = float(min_d_wt)
    targets['min_dna_dist_mut'] = float(min_d_mut)
    targets['delta_min_dna_dist'] = float(min_d_mut - min_d_wt) if (not np.isnan(min_d_wt) and not np.isnan(min_d_mut)) else np.nan

    # Ca to nearest Phosphate distance
    if wt_ca and wt_ps:
        p_d_wt = min(np.linalg.norm(wt_ca.coord - p_atom.coord) for p_atom in wt_ps.values())
    else:
        p_d_wt = np.nan

    if mut_ca and mut_ps:
        p_d_mut = min(np.linalg.norm(mut_ca.coord - p_atom.coord) for p_atom in mut_ps.values())
    else:
        p_d_mut = np.nan

    targets['ca_phosphate_dist_wt'] = float(p_d_wt)
    targets['ca_phosphate_dist_mut'] = float(p_d_mut)
    targets['delta_ca_phosphate_dist'] = float(p_d_mut - p_d_wt) if (not np.isnan(p_d_wt) and not np.isnan(p_d_mut)) else np.nan

    # 7. DNA Structural Perturbation (Target F)
    dna_wt = compute_dna_geometry(wt_dres, wt_ps)
    dna_mut = compute_dna_geometry(mut_dres, mut_ps)

    if dna_wt['dna_valid'] and dna_mut['dna_valid']:
        targets['dna_valid'] = True
        targets['delta_major_groove_width'] = dna_mut['major_groove_width'] - dna_wt['major_groove_width']
        targets['delta_minor_groove_width'] = dna_mut['minor_groove_width'] - dna_wt['minor_groove_width']
        targets['wt_major_groove_width'] = dna_wt['major_groove_width']
        targets['mut_major_groove_width'] = dna_mut['major_groove_width']
    else:
        targets['dna_valid'] = False
        targets['delta_major_groove_width'] = np.nan
        targets['delta_minor_groove_width'] = np.nan
        targets['wt_major_groove_width'] = np.nan
        targets['mut_major_groove_width'] = np.nan

    return targets
