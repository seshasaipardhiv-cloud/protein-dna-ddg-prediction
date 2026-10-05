"""
001_local_field_features.py
Stage 18 Rich Local Perturbation Field & Directional Descriptor Extraction

Constructs:
1. Multi-shell concentric deformation metrics (0-4, 4-8, 8-12, 12-16 A):
   - Mean, median, max, standard deviation of displacement, and affected residue count.
2. Directional deformation decomposition at mutation site:
   - Radial displacement (parallel to protein core-to-surface vector)
   - Tangential displacement
   - Displacement projected along the vector connecting mutation site to closest DNA
   - Normal displacement relative to the protein-DNA interface plane
3. WT-only local structural and chemical descriptors (strict inference boundary):
   - Residue depth, solvent exposure proxy, packing densities, DNA interface distances,
     neighbor counts across distance shells, and mutation chemistry deltas.

Outputs:
- data/structural/stage18_local_field_features.parquet
"""

import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser, Superimposer, NeighborSearch

AA3 = {'ALA', 'ARG', 'ASN', 'ASP', 'CYS', 'GLN', 'GLU', 'GLY', 'HIS', 'ILE',
       'LEU', 'LYS', 'MET', 'PHE', 'PRO', 'SER', 'THR', 'TRP', 'TYR', 'VAL'}
DNA3 = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

AA_PROPS = {
    'ALA': {'mw': 89.1, 'vol': 88.6, 'hydro': 1.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'ARG': {'mw': 174.2, 'vol': 173.4, 'hydro': -4.5, 'charge': 1.0, 'polarity': 1.0, 'aromatic': 0.0},
    'ASN': {'mw': 132.1, 'vol': 114.1, 'hydro': -3.5, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0},
    'ASP': {'mw': 133.1, 'vol': 111.1, 'hydro': -3.5, 'charge': -1.0, 'polarity': 1.0, 'aromatic': 0.0},
    'CYS': {'mw': 121.2, 'vol': 108.5, 'hydro': 2.5, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'GLN': {'mw': 146.2, 'vol': 143.8, 'hydro': -3.5, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0},
    'GLU': {'mw': 147.1, 'vol': 138.4, 'hydro': -3.5, 'charge': -1.0, 'polarity': 1.0, 'aromatic': 0.0},
    'GLY': {'mw': 75.1, 'vol': 60.1, 'hydro': -0.4, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'HIS': {'mw': 155.2, 'vol': 153.2, 'hydro': -3.2, 'charge': 0.1, 'polarity': 1.0, 'aromatic': 1.0},
    'ILE': {'mw': 131.2, 'vol': 166.7, 'hydro': 4.5, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'LEU': {'mw': 131.2, 'vol': 166.7, 'hydro': 3.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'LYS': {'mw': 146.2, 'vol': 168.6, 'hydro': -3.9, 'charge': 1.0, 'polarity': 1.0, 'aromatic': 0.0},
    'MET': {'mw': 149.2, 'vol': 162.9, 'hydro': 1.9, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'PHE': {'mw': 165.2, 'vol': 189.9, 'hydro': 2.8, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 1.0},
    'PRO': {'mw': 115.1, 'vol': 112.7, 'hydro': -1.6, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0},
    'SER': {'mw': 105.1, 'vol': 89.0, 'hydro': -0.8, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0},
    'THR': {'mw': 119.1, 'vol': 116.1, 'hydro': -0.7, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 0.0},
    'TRP': {'mw': 204.2, 'vol': 227.8, 'hydro': -0.9, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 1.0},
    'TYR': {'mw': 181.2, 'vol': 193.6, 'hydro': -1.3, 'charge': 0.0, 'polarity': 1.0, 'aromatic': 1.0},
    'VAL': {'mw': 117.1, 'vol': 140.0, 'hydro': 4.2, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0}
}

AA1_TO_AA3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}

BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'C2', 'C4', 'C5', 'C6', 'C8', 'O2', 'O4', 'O6'}

PDB_DIRS = ['data/raw/pdb', 'data/raw/expanded_pdbs', 'data/structures', 'data/pdb']

def find_pdb(pid):
    pid = str(pid).lower()
    for d in PDB_DIRS:
        p = os.path.join(d, f"{pid}.pdb")
        if os.path.exists(p): return p
    return None

def main():
    print("=" * 80)
    print("STAGE 18 - SCRIPT 001: LOCAL PERTURBATION FIELD & DIRECTIONAL DESCRIPTORS")
    print("=" * 80)

    pairs_p = Path("data/structural/stage14_all_validated_pairs.parquet")
    splits_p = Path("data/structural/stage15_splits.parquet")
    repaired_p = Path("results/stage16/STAGE16_REPAIRED_TARGETS.parquet")

    df_pairs = pd.read_parquet(pairs_p)
    df_splits = pd.read_parquet(splits_p).set_index("pair_id") if splits_p.exists() else pd.DataFrame()
    df_rep = pd.read_parquet(repaired_p).set_index("pair_id")

    parser = PDBParser(QUIET=True)
    struct_cache = {}

    def get_struct(pid):
        if pid not in struct_cache:
            pth = find_pdb(pid)
            struct_cache[pid] = parser.get_structure(pid, pth) if pth else None
        return struct_cache[pid]

    records = []
    print(f"Extracting local perturbation fields for {len(df_pairs)} validated pairs...")

    for idx, row in df_pairs.iterrows():
        pair_id = str(row['pair_id'])
        wt_id = str(row['WT_PDB']).upper()
        mut_id = str(row['MUT_PDB']).upper()
        cw = str(row['protein_chain_WT'])
        cm = str(row['protein_chain_MUT'])
        pos = int(row['mutation_position']) if pd.notna(row['mutation_position']) else None
        mut_str = str(row['mutation_string'])
        q_tier = str(row['quality_tier'])
        bio_key = str(row.get('biological_mutation_key', pair_id))

        split_row = df_splits.loc[pair_id] if pair_id in df_splits.index else {}
        is_dev = bool(split_row.get('is_dev_pool', False))
        split_a = int(split_row.get('split_a_complex_fold', -1))
        split_b = int(split_row.get('split_b_family_fold', -1))

        if pos is None:
            continue

        s_wt = get_struct(wt_id)
        s_mut = get_struct(mut_id)
        if not s_wt or not s_mut:
            continue

        # Extract WT protein CA atoms and DNA atoms
        wt_cas = {}
        wt_prot_atoms = []
        wt_dna_atoms = []
        wt_dna_base_atoms = []
        pos_ca_wt = None
        pos_b_factor = 30.0

        for m in s_wt:
            for c in m:
                if c.id == cw:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in AA3:
                            rnum = r.id[1]
                            for a in r:
                                wt_prot_atoms.append(a)
                                if a.name.strip() == 'CA':
                                    wt_cas[rnum] = a
                                    if rnum == pos:
                                        pos_ca_wt = a
                                        pos_b_factor = float(a.get_bfactor())
                else:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in DNA3:
                            for a in r:
                                wt_dna_atoms.append(a)
                                if a.name.strip().upper() in BASE_ATOMS:
                                    wt_dna_base_atoms.append(a)
            break

        # Extract MUT protein CA atoms
        mut_cas = {}
        pos_ca_mut = None
        for m in s_mut:
            for c in m:
                if c.id == cm:
                    for r in c:
                        if r.id[0] != ' ': continue
                        rn = r.resname.strip().upper()
                        if rn in AA3:
                            rnum = r.id[1]
                            if 'CA' in r:
                                mut_cas[rnum] = r['CA']
                                if rnum == pos:
                                    pos_ca_mut = r['CA']
            break

        if pos_ca_wt is None or pos_ca_mut is None:
            continue

        # Kabsch alignment on shared non-mutated residues
        shared_res = sorted(list(set(wt_cas.keys()) & set(mut_cas.keys()) - {pos}))
        if len(shared_res) < 5:
            continue

        wt_atoms_align = [wt_cas[r] for r in shared_res]
        mut_atoms_align = [mut_cas[r] for r in shared_res]

        sup = Superimposer()
        sup.set_atoms(wt_atoms_align, mut_atoms_align)
        rot, tran = sup.rotran

        # Aligned MUT coordinates
        mut_coords_aligned = {}
        for rnum, ca_atom in mut_cas.items():
            mut_coords_aligned[rnum] = np.dot(ca_atom.coord, rot) + tran

        pos_mut_aligned = mut_coords_aligned[pos]
        disp_vec = pos_mut_aligned - pos_ca_wt.coord
        total_ca_disp = float(np.linalg.norm(disp_vec))

        # 1. Concentric distance shells around mutation site in WT
        shells = [
            ('shell_0_4', 0.0, 4.0),
            ('shell_4_8', 4.0, 8.0),
            ('shell_8_12', 8.0, 12.0),
            ('shell_12_16', 12.0, 16.0)
        ]

        shell_metrics = {}
        for s_name, r_min, r_max in shells:
            nbr_res = [
                r for r in shared_res
                if r_min < np.linalg.norm(wt_cas[r].coord - pos_ca_wt.coord) <= r_max
            ]
            if len(nbr_res) > 0:
                disps = [
                    np.linalg.norm(mut_coords_aligned[r] - wt_cas[r].coord)
                    for r in nbr_res
                ]
                shell_metrics[f"TARGET_{s_name}_mean_disp"] = float(np.mean(disps))
                shell_metrics[f"TARGET_{s_name}_median_disp"] = float(np.median(disps))
                shell_metrics[f"TARGET_{s_name}_max_disp"] = float(np.max(disps))
                shell_metrics[f"TARGET_{s_name}_std_disp"] = float(np.std(disps)) if len(disps) > 1 else 0.0
                shell_metrics[f"TARGET_{s_name}_n_res"] = len(nbr_res)
            else:
                shell_metrics[f"TARGET_{s_name}_mean_disp"] = 0.0
                shell_metrics[f"TARGET_{s_name}_median_disp"] = 0.0
                shell_metrics[f"TARGET_{s_name}_max_disp"] = 0.0
                shell_metrics[f"TARGET_{s_name}_std_disp"] = 0.0
                shell_metrics[f"TARGET_{s_name}_n_res"] = 0

        # 2. Directional deformation at mutation site
        prot_cas_wt = np.array([ca.coord for ca in wt_cas.values()])
        prot_centroid_wt = np.mean(prot_cas_wt, axis=0) if len(prot_cas_wt) > 0 else np.zeros(3)

        rad_vec = pos_ca_wt.coord - prot_centroid_wt
        rad_norm = np.linalg.norm(rad_vec)
        u_rad = rad_vec / rad_norm if rad_norm > 1e-4 else np.array([1.0, 0.0, 0.0])

        disp_radial = float(np.dot(disp_vec, u_rad))
        disp_tangential = float(np.linalg.norm(disp_vec - disp_radial * u_rad))

        # Vector towards DNA
        if len(wt_dna_atoms) > 0:
            dna_coords = np.array([a.coord for a in wt_dna_atoms])
            dists_to_dna = np.linalg.norm(dna_coords - pos_ca_wt.coord, axis=1)
            closest_dna_atom = wt_dna_atoms[int(np.argmin(dists_to_dna))]
            dna_vec = closest_dna_atom.coord - pos_ca_wt.coord
            dna_norm = np.linalg.norm(dna_vec)
            u_dna = dna_vec / dna_norm if dna_norm > 1e-4 else np.array([0.0, 1.0, 0.0])
            disp_towards_dna = float(np.dot(disp_vec, u_dna))
            disp_normal_dna = float(np.linalg.norm(disp_vec - disp_towards_dna * u_dna))
            wt_min_dna_dist = float(dna_norm)
        else:
            disp_towards_dna = 0.0
            disp_normal_dna = total_ca_disp
            wt_min_dna_dist = 999.0

        if len(wt_dna_base_atoms) > 0:
            dna_base_coords = np.array([a.coord for a in wt_dna_base_atoms])
            wt_dna_base_min_dist = float(np.min(np.linalg.norm(dna_base_coords - pos_ca_wt.coord, axis=1)))
        else:
            wt_dna_base_min_dist = wt_min_dna_dist

        # 3. WT-only local structural descriptors
        ns_prot = NeighborSearch(wt_prot_atoms)
        packing_6A = len(ns_prot.search(pos_ca_wt.coord, 6.0, level='A'))
        packing_8A = len(ns_prot.search(pos_ca_wt.coord, 8.0, level='A'))
        packing_12A = len(ns_prot.search(pos_ca_wt.coord, 12.0, level='A'))

        nbr_res_4A = sum(1 for ca in wt_cas.values() if 0.1 < np.linalg.norm(ca.coord - pos_ca_wt.coord) <= 4.0)
        nbr_res_8A = sum(1 for ca in wt_cas.values() if 0.1 < np.linalg.norm(ca.coord - pos_ca_wt.coord) <= 8.0)
        nbr_res_12A = sum(1 for ca in wt_cas.values() if 0.1 < np.linalg.norm(ca.coord - pos_ca_wt.coord) <= 12.0)
        nbr_res_16A = sum(1 for ca in wt_cas.values() if 0.1 < np.linalg.norm(ca.coord - pos_ca_wt.coord) <= 16.0)

        # Interface contacts in WT
        if len(wt_dna_atoms) > 0:
            ns_dna = NeighborSearch(wt_dna_atoms)
            wt_mut_site_contacts = len(ns_dna.search(pos_ca_wt.coord, 4.5, level='A'))
            # Total contacts across all protein atoms
            wt_total_interface_contacts = sum(1 for pa in wt_prot_atoms if len(ns_dna.search(pa.coord, 4.5, level='A')) > 0)
        else:
            wt_mut_site_contacts = 0
            wt_total_interface_contacts = 0

        # Solvent exposure / residue depth proxy
        residue_depth = float(rad_norm)
        solvent_exposure_proxy = float(packing_6A / 40.0)

        # Mutation chemistry
        wt_aa = None
        mut_aa = None
        if len(mut_str) >= 3 and mut_str[0].isalpha() and mut_str[-1].isalpha():
            wt_aa = AA1_TO_AA3.get(mut_str[0].upper())
            mut_aa = AA1_TO_AA3.get(mut_str[-1].upper())

        wt_props = AA_PROPS.get(wt_aa, {'mw': 120.0, 'vol': 130.0, 'hydro': 0.0, 'charge': 0.0, 'polarity': 0.0, 'aromatic': 0.0})
        mut_props = AA_PROPS.get(mut_aa, wt_props)

        # Canonical targets from Stage 16
        rep_row = df_rep.loc[pair_id] if pair_id in df_rep.index else {}
        canonical_int_def = float(rep_row.get('internal_deformation_repaired', np.nan))
        canonical_ca_disp = float(rep_row.get('ca_displacement_repaired', np.nan))
        canonical_delta_contacts = float(rep_row.get('delta_contacts_repaired', np.nan))

        row_dict = {
            # Identifiers
            'pair_id': pair_id,
            'WT_PDB': wt_id,
            'MUT_PDB': mut_id,
            'quality_tier': q_tier,
            'is_dev_pool': is_dev,
            'split_a_complex_fold': split_a,
            'split_b_family_fold': split_b,
            'biological_mutation_key': bio_key,

            # Canonical Supervised Targets
            'TARGET_internal_deformation_8A': canonical_int_def,
            'TARGET_ca_displacement_aligned': canonical_ca_disp,
            'TARGET_delta_contacts': canonical_delta_contacts,

            # Directional Targets
            'TARGET_disp_radial': disp_radial,
            'TARGET_disp_tangential': disp_tangential,
            'TARGET_disp_towards_dna': disp_towards_dna,
            'TARGET_disp_normal_dna': disp_normal_dna,

            # WT-Only Causal Input Features
            'INPUT_wt_residue_depth': residue_depth,
            'INPUT_wt_solvent_exposure': solvent_exposure_proxy,
            'INPUT_wt_packing_6A': float(packing_6A),
            'INPUT_wt_packing_8A': float(packing_8A),
            'INPUT_wt_packing_12A': float(packing_12A),
            'INPUT_wt_nbr_residues_4A': float(nbr_res_4A),
            'INPUT_wt_nbr_residues_8A': float(nbr_res_8A),
            'INPUT_wt_nbr_residues_12A': float(nbr_res_12A),
            'INPUT_wt_nbr_residues_16A': float(nbr_res_16A),
            'INPUT_wt_mut_site_interface_contacts': float(wt_mut_site_contacts),
            'INPUT_wt_total_interface_contacts': float(wt_total_interface_contacts),
            'INPUT_wt_dna_min_dist': wt_min_dna_dist,
            'INPUT_wt_dna_base_min_dist': wt_dna_base_min_dist,
            'INPUT_wt_b_factor': pos_b_factor,

            # Mutation Chemistry Deltas
            'INPUT_mut_delta_mw': mut_props['mw'] - wt_props['mw'],
            'INPUT_mut_delta_vol': mut_props['vol'] - wt_props['vol'],
            'INPUT_mut_delta_hydro': mut_props['hydro'] - wt_props['hydro'],
            'INPUT_mut_delta_charge': mut_props['charge'] - wt_props['charge'],
            'INPUT_mut_delta_polarity': mut_props['polarity'] - wt_props['polarity'],
            'INPUT_mut_delta_aromatic': mut_props['aromatic'] - wt_props['aromatic']
        }

        # Merge shell metrics into row
        row_dict.update(shell_metrics)
        records.append(row_dict)

    df_out = pd.DataFrame(records)
    print(f"Total processed pairs: {len(df_out)}")
    out_p = Path("data/structural/stage18_local_field_features.parquet")
    df_out.to_parquet(out_p, index=False)
    print(f"Saved local field features to {out_p} ({os.path.getsize(out_p):,} bytes)")

if __name__ == '__main__':
    main()
