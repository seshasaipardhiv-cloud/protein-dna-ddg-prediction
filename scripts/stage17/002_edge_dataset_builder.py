"""
002_edge_dataset_builder.py
Stage 17 Mechanistic Edge Dataset Builder

Constructs the true edge-level candidate interaction dataset for all 298 validated pairs.
Enforces strict inference-causality:
- Candidate edges e = (p_res, d_res) are discovered strictly from the WT structure + mutation position
- Input features are derived strictly from WT coordinates and mutation identity
- MUT coordinates are used SOLELY to define supervised labels:
    y_loss(e) = 1 if e in WT_contacts and e not in MUT_contacts else 0
    y_gain(e) = 1 if e not in WT_contacts and e in MUT_contacts else 0

Outputs:
- data/structural/stage17_edge_dataset.parquet
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, NeighborSearch
from scipy.spatial.distance import cdist

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

AA_PROPS = {
    'ALA': {'mw': 89.1, 'vol': 88.6, 'hydro': 1.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'ARG': {'mw': 174.2, 'vol': 173.4, 'hydro': -4.5, 'charge': 1.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 5, 'h_acceptors': 1},
    'ASN': {'mw': 132.1, 'vol': 114.1, 'hydro': -3.5, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 2, 'h_acceptors': 2},
    'ASP': {'mw': 133.1, 'vol': 111.1, 'hydro': -3.5, 'charge': -1.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 3},
    'CYS': {'mw': 121.2, 'vol': 108.5, 'hydro': 2.5, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'GLN': {'mw': 146.2, 'vol': 143.8, 'hydro': -3.5, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 2, 'h_acceptors': 2},
    'GLU': {'mw': 147.1, 'vol': 138.4, 'hydro': -3.5, 'charge': -1.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 3},
    'GLY': {'mw': 75.1, 'vol': 60.1, 'hydro': -0.4, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'HIS': {'mw': 155.2, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1, 'polarity': 1.0, 'aromatic': 1.0, 'h_donors': 2, 'h_acceptors': 2},
    'ILE': {'mw': 131.2, 'vol': 166.7, 'hydro': 4.5, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'LEU': {'mw': 131.2, 'vol': 166.7, 'hydro': 3.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'LYS': {'mw': 146.2, 'vol': 168.6, 'hydro': -3.9, 'charge': 1.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 3, 'h_acceptors': 1},
    'MET': {'mw': 149.2, 'vol': 162.9, 'hydro': 1.9, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1},
    'PHE': {'mw': 165.2, 'vol': 189.9, 'hydro': 2.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 1.0, 'h_donors': 1, 'h_acceptors': 1},
    'PRO': {'mw': 115.1, 'vol': 112.7, 'hydro': -1.6, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 0, 'h_acceptors': 1},
    'SER': {'mw': 105.1, 'vol': 89.0, 'hydro': -0.8, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 2, 'h_acceptors': 2},
    'THR': {'mw': 119.1, 'vol': 116.1, 'hydro': -0.7, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0, 'h_donors': 2, 'h_acceptors': 2},
    'TRP': {'mw': 204.2, 'vol': 227.8, 'hydro': -0.9, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 1.0, 'h_donors': 2, 'h_acceptors': 1},
    'TYR': {'mw': 181.2, 'vol': 193.6, 'hydro': -1.3, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 1.0, 'h_donors': 2, 'h_acceptors': 2},
    'VAL': {'mw': 117.1, 'vol': 140.0, 'hydro': 4.2, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1}
}

AA1_TO_AA3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'C2', 'C4', 'C5', 'C6', 'C8', 'O2', 'O4', 'O6'}
SUGAR_ATOMS = {"C1'", "C2'", "C3'", "C4'", "C5'", "O3'", "O4'", "O5'"}
PHOSPHATE_ATOMS = {'P', 'OP1', 'OP2', 'O1P', 'O2P'}
BACKBONE_ATOMS = {'N', 'CA', 'C', 'O'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pid):
    pid = str(pid).lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p):
            return p
    return None

def standardize_dna_name(rn):
    rn = rn.strip().upper()
    if rn in ['ADE', 'A', 'DA']: return 'DA'
    if rn in ['CYT', 'C', 'DC']: return 'DC'
    if rn in ['GUA', 'G', 'DG']: return 'DG'
    if rn in ['THY', 'T', 'DT']: return 'DT'
    return rn

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 002: MECHANISTIC EDGE DATASET BUILDER")
    print("=" * 80)

    pairs_p = Path("data/structural/stage14_all_validated_pairs.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    targets_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")

    df_pairs = pd.read_parquet(pairs_p)
    df_splits = pd.read_parquet(splits_p).set_index("pair_id") if splits_p.exists() else pd.DataFrame()
    df_targets = pd.read_parquet(targets_p).set_index("pair_id") if targets_p.exists() else pd.DataFrame()

    parser = PDBParser(QUIET=True)
    struct_cache = {}

    def get_struct(pid):
        if pid not in struct_cache:
            pth = find_pdb(pid)
            if pth:
                struct_cache[pid] = parser.get_structure(pid, pth)
            else:
                struct_cache[pid] = None
        return struct_cache[pid]

    edge_rows = []
    print(f"Building mechanistic candidate edges for {len(df_pairs)} validated pairs...")

    for idx, row in df_pairs.iterrows():
        pair_id = str(row['pair_id'])
        wt_id = str(row['WT_PDB']).upper()
        mut_id = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        cm = str(row['protein_chain_MUT'])
        pos = int(row['mutation_position']) if pd.notna(row['mutation_position']) else None
        mut_str = str(row['mutation_string'])
        q_tier = str(row['quality_tier'])

        split_row = df_splits.loc[pair_id] if pair_id in df_splits.index else {}
        is_dev = bool(split_row.get('is_dev_pool', False))
        is_bench_d = bool(split_row.get('is_benchmark_d', False))
        split_a = int(split_row.get('split_a_complex_fold', -1))
        split_b = int(split_row.get('split_b_family_fold', -1))

        # Mutation chemistry deltas
        wt_aa = None
        mut_aa = None
        if len(mut_str) >= 3 and mut_str[0].isalpha() and mut_str[-1].isalpha():
            wt_aa = AA1_TO_AA3.get(mut_str[0].upper())
            mut_aa = AA1_TO_AA3.get(mut_str[-1].upper())

        wt_props = AA_PROPS.get(wt_aa, {'mw': 120.0, 'vol': 130.0, 'hydro': 0.0, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1})
        mut_props = AA_PROPS.get(mut_aa, wt_props)

        mut_delta_mw = mut_props['mw'] - wt_props['mw']
        mut_delta_vol = mut_props['vol'] - wt_props['vol']
        mut_delta_hydro = mut_props['hydro'] - wt_props['hydro']
        mut_delta_charge = mut_props['charge'] - wt_props['charge']
        mut_delta_polarity = mut_props['polarity'] - wt_props['polarity']
        mut_delta_aromatic = mut_props['aromatic'] - wt_props['aromatic']
        mut_delta_h_donors = mut_props['h_donors'] - wt_props['h_donors']
        mut_delta_h_acceptors = mut_props['h_acceptors'] - wt_props['h_acceptors']

        s_wt = get_struct(wt_id)
        s_mut = get_struct(mut_id)
        if not s_wt or not s_mut:
            continue

        # Extract WT protein chain atoms & DNA atoms
        wt_prot_residues = {} # resnum -> {'name': rn, 'atoms': [atoms], 'ca': coord, 'coords': np.array}
        wt_dna_residues = {}  # (chain, resnum) -> {'name': rn, 'atoms': [atoms], 'p': coord, 'coords': np.array}
        all_wt_prot_atoms = []
        all_wt_dna_atoms = []
        pos_ca_coord = None

        for m in s_wt:
            for c in m:
                if c.id == cw:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in AA3:
                            rnum = r.id[1]
                            atms = [a for a in r]
                            ca_c = r['CA'].coord if 'CA' in r else (atms[0].coord if atms else None)
                            coords = np.array([a.coord for a in atms], dtype=np.float32)
                            wt_prot_residues[rnum] = {'name': rn, 'atoms': atms, 'ca': ca_c, 'coords': coords}
                            all_wt_prot_atoms.extend(atms)
                            if rnum == pos and ca_c is not None:
                                pos_ca_coord = ca_c
                else:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in DNA3:
                            rk = (c.id, r.id[1])
                            atms = [a for a in r]
                            p_c = r['P'].coord if 'P' in r else (atms[0].coord if atms else None)
                            coords = np.array([a.coord for a in atms], dtype=np.float32)
                            wt_dna_residues[rk] = {'name': standardize_dna_name(rn), 'atoms': atms, 'p': p_c, 'coords': coords}
                            all_wt_dna_atoms.extend(atms)
            break

        if not wt_prot_residues or not wt_dna_residues:
            continue

        # Compute protein chain centroid in WT
        prot_cas = [r['ca'] for r in wt_prot_residues.values() if r['ca'] is not None]
        prot_centroid = np.mean(prot_cas, axis=0) if prot_cas else np.zeros(3)

        # Build NeighborSearch on all WT DNA atoms
        ns_wt_dna = NeighborSearch(all_wt_dna_atoms)
        ns_wt_prot = NeighborSearch(all_wt_prot_atoms)

        # Discovered candidate edges strictly from WT geometry:
        # 1. Any protein residue with atom <= 6.0 A to DNA
        # 2. Plus any protein residue within 10.0 A of mutation site with atom <= 8.0 A to DNA
        candidate_p_resnums = set()
        for rnum, rdata in wt_prot_residues.items():
            ca_c = rdata['ca']
            dist_to_mut = float(np.linalg.norm(ca_c - pos_ca_coord)) if (ca_c is not None and pos_ca_coord is not None) else 999.0
            search_rad = 8.0 if (dist_to_mut <= 10.0) else 6.0
            for a in rdata['atoms']:
                if ns_wt_dna.search(a.coord, search_rad, level='A'):
                    candidate_p_resnums.add(rnum)
                    break

        if not candidate_p_resnums:
            continue

        # Extract MUT protein chain & DNA atoms for ground truth labeling
        mut_prot_residues = {}
        mut_dna_residues = {}
        for m in s_mut:
            for c in m:
                if c.id == cm:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in AA3:
                            rnum = r.id[1]
                            atms = [a for a in r]
                            mut_prot_residues[rnum] = {'name': rn, 'atoms': atms, 'coords': np.array([a.coord for a in atms], dtype=np.float32)}
                else:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in DNA3:
                            rk = (c.id, r.id[1])
                            atms = [a for a in r]
                            mut_dna_residues[rk] = {'name': standardize_dna_name(rn), 'atoms': atms, 'coords': np.array([a.coord for a in atms], dtype=np.float32)}
            break

        # Compute local coordination and interface density in WT
        # First compute all pairwise minimum distances for candidate p_residues
        wt_edge_dists = {} # (prnum, drk) -> (min_dist, closest_pa, closest_da, num_contacts)
        for prnum in candidate_p_resnums:
            p_data = wt_prot_residues[prnum]
            p_coords = p_data['coords']
            for drk, d_data in wt_dna_residues.items():
                d_coords = d_data['coords']
                # Fast bounding box check
                if np.min(np.abs(p_data['ca'] - (d_data['p'] if d_data['p'] is not None else d_coords[0]))) > 15.0:
                    continue
                dists = cdist(p_coords, d_coords)
                min_d = float(np.min(dists))
                if min_d <= 6.0 or (pos_ca_coord is not None and float(np.linalg.norm(p_data['ca'] - pos_ca_coord)) <= 10.0 and min_d <= 8.0):
                    min_idx = np.unravel_index(np.argmin(dists), dists.shape)
                    closest_pa = p_data['atoms'][min_idx[0]]
                    closest_da = d_data['atoms'][min_idx[1]]
                    multiplicity = int(np.sum(dists <= 4.5))
                    wt_edge_dists[(prnum, drk)] = (min_d, closest_pa, closest_da, multiplicity)

        # WT coordination counts
        wt_p_coord_cnt = {}
        wt_d_coord_cnt = {}
        for (prnum, drk), (min_d, _, _, _) in wt_edge_dists.items():
            if min_d <= 4.5:
                wt_p_coord_cnt[prnum] = wt_p_coord_cnt.get(prnum, 0) + 1
                wt_d_coord_cnt[drk] = wt_d_coord_cnt.get(drk, 0) + 1

        # Now evaluate each candidate edge
        for (prnum, drk), (min_d_wt, closest_pa, closest_da, multiplicity) in wt_edge_dists.items():
            p_data = wt_prot_residues[prnum]
            d_data = wt_dna_residues[drk]
            d_chain, d_resnum = drk

            ca_c = p_data['ca']
            p_c = d_data['p']
            dist_to_mut = float(np.linalg.norm(ca_c - pos_ca_coord)) if (ca_c is not None and pos_ca_coord is not None) else 999.0
            dist_to_cent = float(np.linalg.norm(ca_c - prot_centroid)) if ca_c is not None else 999.0
            ca_p_dist = float(np.linalg.norm(ca_c - p_c)) if (ca_c is not None and p_c is not None) else 999.0

            # Local packing in WT
            packing_6A = len(ns_wt_prot.search(ca_c, 6.0, level='A')) if ca_c is not None else 0
            packing_10A = len(ns_wt_prot.search(ca_c, 10.0, level='A')) if ca_c is not None else 0

            # Protein residue chemistry
            pr_name = p_data['name']
            pr_props = AA_PROPS.get(pr_name, {'mw': 120.0, 'vol': 130.0, 'hydro': 0.0, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0, 'h_donors': 1, 'h_acceptors': 1})

            # DNA chemistry & groove context
            da_name = closest_da.name.strip().upper()
            d_is_purine = 1 if d_data['name'] in ['DA', 'DG'] else 0
            d_is_gc = 1 if d_data['name'] in ['DC', 'DG'] else 0
            d_is_base_contact = 1 if da_name in BASE_ATOMS else 0
            d_is_sugar_contact = 1 if da_name in SUGAR_ATOMS else 0
            d_is_phosphate_contact = 1 if da_name in PHOSPHATE_ATOMS else 0

            pa_name = closest_pa.name.strip().upper()
            p_is_backbone = 1 if pa_name in BACKBONE_ATOMS else 0
            p_is_sidechain = 1 if not p_is_backbone else 0

            # Edge contact type
            is_sidechain_base = 1 if (p_is_sidechain and d_is_base_contact) else 0
            is_sidechain_backbone = 1 if (p_is_sidechain and (d_is_sugar_contact or d_is_phosphate_contact)) else 0
            is_backbone_contact = 1 if p_is_backbone else 0

            # Ground truth from MUT structure
            min_d_mut = 999.0
            if prnum in mut_prot_residues and drk in mut_dna_residues:
                mp_coords = mut_prot_residues[prnum]['coords']
                md_coords = mut_dna_residues[drk]['coords']
                min_d_mut = float(np.min(cdist(mp_coords, md_coords)))

            is_wt_contact = int(min_d_wt <= 4.5)
            is_mut_contact = int(min_d_mut <= 4.5)

            y_loss = 1 if (is_wt_contact == 1 and is_mut_contact == 0) else 0
            y_gain = 1 if (is_wt_contact == 0 and is_mut_contact == 1) else 0
            y_retained = 1 if (is_wt_contact == 1 and is_mut_contact == 1) else 0

            edge_rows.append({
                # Identifiers & Grouping
                'pair_id': pair_id,
                'WT_PDB': wt_id,
                'MUT_PDB': mut_id,
                'protein_chain': cw,
                'protein_res_num': prnum,
                'protein_res_name': pr_name,
                'dna_chain': d_chain,
                'dna_res_num': d_resnum,
                'dna_res_name': d_data['name'],
                'quality_tier': q_tier,
                'is_dev_pool': is_dev,
                'is_benchmark_d': is_bench_d,
                'split_a_complex_fold': split_a,
                'split_b_family_fold': split_b,

                # Protein-side WT features
                'INPUT_p_is_mut_site': int(prnum == pos),
                'INPUT_p_dist_to_mutation': dist_to_mut,
                'INPUT_p_dist_to_centroid': dist_to_cent,
                'INPUT_p_mw': pr_props['mw'],
                'INPUT_p_vol': pr_props['vol'],
                'INPUT_p_hydro': pr_props['hydro'],
                'INPUT_p_charge': pr_props['charge'],
                'INPUT_p_polarity': pr_props['polarity'],
                'INPUT_p_aromatic': pr_props['aromatic'],
                'INPUT_p_h_donors': pr_props['h_donors'],
                'INPUT_p_h_acceptors': pr_props['h_acceptors'],
                'INPUT_p_packing_6A': packing_6A,
                'INPUT_p_packing_10A': packing_10A,

                # DNA-side WT features
                'INPUT_d_is_purine': d_is_purine,
                'INPUT_d_is_gc': d_is_gc,
                'INPUT_d_is_base_contact': d_is_base_contact,
                'INPUT_d_is_sugar_contact': d_is_sugar_contact,
                'INPUT_d_is_phosphate_contact': d_is_phosphate_contact,

                # Interface Geometry WT features
                'INPUT_wt_min_distance': min_d_wt,
                'INPUT_wt_ca_p_distance': ca_p_dist,
                'INPUT_wt_is_contact': is_wt_contact,
                'INPUT_wt_edge_multiplicity': multiplicity,
                'INPUT_wt_is_sidechain_base': is_sidechain_base,
                'INPUT_wt_is_sidechain_backbone': is_sidechain_backbone,
                'INPUT_wt_is_backbone_contact': is_backbone_contact,
                'INPUT_wt_p_coordination': wt_p_coord_cnt.get(prnum, 0),
                'INPUT_wt_d_coordination': wt_d_coord_cnt.get(drk, 0),

                # Mutation Relation features
                'INPUT_mut_delta_mw': mut_delta_mw,
                'INPUT_mut_delta_vol': mut_delta_vol,
                'INPUT_mut_delta_hydro': mut_delta_hydro,
                'INPUT_mut_delta_charge': mut_delta_charge,
                'INPUT_mut_delta_polarity': mut_delta_polarity,
                'INPUT_mut_delta_aromatic': mut_delta_aromatic,
                'INPUT_mut_delta_h_donors': mut_delta_h_donors,
                'INPUT_mut_delta_h_acceptors': mut_delta_h_acceptors,
                'INPUT_dist_decay_delta_charge': mut_delta_charge / (1.0 + dist_to_mut),
                'INPUT_dist_decay_delta_vol': mut_delta_vol / (1.0 + dist_to_mut),
                'INPUT_dist_decay_delta_hydro': mut_delta_hydro / (1.0 + dist_to_mut),

                # Ground Truth Targets (MUT structure evaluation only)
                'TARGET_mut_min_distance': min_d_mut,
                'TARGET_mut_is_contact': is_mut_contact,
                'TARGET_y_loss': y_loss,
                'TARGET_y_gain': y_gain,
                'TARGET_y_retained': y_retained
            })

    df_out = pd.DataFrame(edge_rows)
    print(f"Total candidate edges extracted: {len(df_out)}")
    print(f"Dev pool candidate edges: {len(df_out[df_out['is_dev_pool']])}")
    print(f"Benchmark D candidate edges: {len(df_out[df_out['is_benchmark_d']])}")

    wt_contacts = df_out[df_out['INPUT_wt_is_contact'] == 1]
    loss_prev = wt_contacts['TARGET_y_loss'].mean()
    print(f"WT contacts total: {len(wt_contacts)} | Loss prevalence: {loss_prev*100:.2f}% ({wt_contacts['TARGET_y_loss'].sum()} / {len(wt_contacts)})")

    wt_noncontacts = df_out[df_out['INPUT_wt_is_contact'] == 0]
    gain_prev = wt_noncontacts['TARGET_y_gain'].mean()
    print(f"WT non-contacts total: {len(wt_noncontacts)} | Gain prevalence: {gain_prev*100:.2f}% ({wt_noncontacts['TARGET_y_gain'].sum()} / {len(wt_noncontacts)})")

    out_p = Path("data/structural/stage17_edge_dataset.parquet")
    df_out.to_parquet(out_p, index=False)
    print(f"Saved dataset to {out_p} ({os.path.getsize(out_p):,} bytes)")

if __name__ == '__main__':
    main()
