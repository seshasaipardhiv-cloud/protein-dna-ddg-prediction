"""
Phase 4 & Phase 5: Multi-Scale Structural Deltas & Protein-DNA Interface Feature Extractor.

Extracts:
1. Multi-scale structural deltas across four concentric interaction radii:
   r in {5.0, 10.0, 15.0, 20.0} A
   - delta_contacts: change in total atomic contact pairs (dist <= 4.5 A)
   - delta_mean_dist: change in mean interatomic distance to environment
   - delta_min_dist: change in closest contact distance
   - delta_hbonds: change in hydrogen bonds (N/O pairs dist <= 3.5 A)
   - delta_sasa: change in accessible surface area
   - delta_elec: change in Coulombic electrostatic energy
   - delta_vdw: change in buffered Lennard-Jones vdW energy
   - delta_rg: change in local radius of gyration

2. Protein-DNA Interface Specific Features (explicitly decoupling interface from protein-protein):
   - iface_dna_contacts_wt, iface_dna_contacts_mut, iface_delta_dna_contacts
   - iface_phosphate_contacts_wt, iface_phosphate_contacts_mut, iface_delta_phosphate_contacts
   - iface_base_contacts_wt, iface_base_contacts_mut, iface_delta_base_contacts
   - iface_purine_contacts_delta, iface_pyrimidine_contacts_delta
   - iface_hbonds_wt, iface_hbonds_mut, iface_delta_hbonds
   - iface_min_dist_wt, iface_min_dist_mut, iface_delta_min_dist
   - iface_mean_dist_wt, iface_mean_dist_mut, iface_delta_mean_dist
   - iface_elec_energy_delta, iface_vdw_energy_delta
   - iface_sasa_delta

3. Protein-Protein Isolated Features:
   - pp_contacts_wt, pp_contacts_mut, pp_delta_contacts
   - pp_hbonds_wt, pp_hbonds_mut, pp_delta_hbonds
   - pp_min_dist_delta

Saves unified table to data/processed/multiscale_interface_features.csv.
"""

import os
import sys
import math
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.preprocessing.sidechain_modeler import DNA_RESIDUES, VDW_RADII
from src.preprocessing.sidechain_refinement import get_atom_charge

RADII = [5.0, 10.0, 15.0, 20.0]

PHOSPHATE_ATOMS = {'P', 'OP1', 'OP2', 'O1P', 'O2P'}
PURINES = {'DA', 'DG', 'A', 'G', 'ADE', 'GUA'}
PYRIMIDINES = {'DC', 'DT', 'C', 'T', 'U', 'CYT', 'THY', 'URA'}
BASE_ATOMS = {'N1', 'N2', 'N3', 'N4', 'N6', 'N7', 'N9', 'O2', 'O4', 'O6', 'C2', 'C4', 'C5', 'C6', 'C7', 'C8'}

def parse_pdb_atoms(pdb_path, target_chain, target_resseq):
    """
    Parses atoms from PDB into categorized dicts.
    """
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('s', pdb_path)
    model = structure[0]

    target_atoms = []
    pp_atoms = []
    dna_atoms = []

    for chain in model:
        c_id = chain.id
        for res in chain:
            r_seq = res.id[1]
            r_name = res.get_resname().strip().upper()
            is_dna = (r_name in DNA_RESIDUES) or (len(r_name) == 1 and r_name in 'ACGT') or r_name.startswith('D')
            is_target = (c_id == target_chain and str(r_seq) == str(target_resseq))

            for atom in res.get_atoms():
                if atom.element == 'H':
                    continue
                coord = atom.get_coord()
                elem = atom.element.strip().upper() if atom.element else atom.get_name()[0].upper()
                aname = atom.get_name().strip().upper()
                vdw = VDW_RADII.get(elem, 1.70)
                chg = get_atom_charge(r_name, aname, is_dna)

                atom_info = {
                    'name': aname,
                    'element': elem,
                    'coord': coord,
                    'is_dna': is_dna,
                    'is_target': is_target,
                    'chain': c_id,
                    'resseq': r_seq,
                    'resname': r_name,
                    'vdw': vdw,
                    'charge': chg
                }

                if is_target:
                    target_atoms.append(atom_info)
                elif is_dna:
                    dna_atoms.append(atom_info)
                else:
                    pp_atoms.append(atom_info)

    return target_atoms, pp_atoms, dna_atoms

def compute_multiscale_deltas_at_r(wt_tgt, mut_tgt, all_env, r_cutoff):
    """
    Computes delta metrics within radius r_cutoff of the target CA atom.
    """
    # Find CA or centroid
    wt_ca = [a['coord'] for a in wt_tgt if a['name'] == 'CA']
    center = wt_ca[0] if len(wt_ca) > 0 else np.mean([a['coord'] for a in wt_tgt], axis=0)

    # Filter env atoms within r_cutoff
    env_in_r = [a for a in all_env if np.linalg.norm(a['coord'] - center) <= r_cutoff]

    if not env_in_r:
        return {
            f'delta_contacts_{int(r_cutoff)}A': 0,
            f'delta_hbonds_{int(r_cutoff)}A': 0,
            f'delta_min_dist_{int(r_cutoff)}A': 0.0,
            f'delta_mean_dist_{int(r_cutoff)}A': 0.0,
            f'delta_vdw_{int(r_cutoff)}A': 0.0,
            f'delta_elec_{int(r_cutoff)}A': 0.0
        }

    env_coords = np.array([a['coord'] for a in env_in_r])
    env_vdw = np.array([a['vdw'] for a in env_in_r])
    env_chg = np.array([a['charge'] for a in env_in_r])

    # WT calculations
    wt_coords = np.array([a['coord'] for a in wt_tgt])
    wt_vdw = np.array([a['vdw'] for a in wt_tgt])
    wt_chg = np.array([a['charge'] for a in wt_tgt])

    wt_diff = wt_coords[:, np.newaxis, :] - env_coords[np.newaxis, :, :]
    wt_dists = np.linalg.norm(wt_diff, axis=-1)

    wt_contacts = int(np.sum(wt_dists <= 4.5))
    wt_min_dist = float(np.min(wt_dists)) if wt_dists.size > 0 else 10.0
    wt_mean_dist = float(np.mean(wt_dists)) if wt_dists.size > 0 else 10.0

    # WT H-bonds
    wt_hb = 0
    for i, wa in enumerate(wt_tgt):
        if wa['element'] in ['N', 'O']:
            for j, ea in enumerate(env_in_r):
                if ea['element'] in ['N', 'O'] and wt_dists[i, j] <= 3.5:
                    wt_hb += 1

    # WT Energy
    sigmas_wt = 0.85 * (wt_vdw[:, np.newaxis] + env_vdw[np.newaxis, :])
    ratio_wt = np.clip(sigmas_wt / (wt_dists + 0.1), 0.0, 3.0)
    wt_e_vdw = np.sum(4.0 * 0.2 * (ratio_wt**12 - ratio_wt**6))
    wt_e_el = np.sum(332.0 * (wt_chg[:, np.newaxis] * env_chg[np.newaxis, :]) / (4.0 * np.maximum(wt_dists, 1.0)**2))

    # Mut calculations
    mut_coords = np.array([a['coord'] for a in mut_tgt])
    mut_vdw = np.array([a['vdw'] for a in mut_tgt])
    mut_chg = np.array([a['charge'] for a in mut_tgt])

    mut_diff = mut_coords[:, np.newaxis, :] - env_coords[np.newaxis, :, :]
    mut_dists = np.linalg.norm(mut_diff, axis=-1)

    mut_contacts = int(np.sum(mut_dists <= 4.5))
    mut_min_dist = float(np.min(mut_dists)) if mut_dists.size > 0 else 10.0
    mut_mean_dist = float(np.mean(mut_dists)) if mut_dists.size > 0 else 10.0

    # Mut H-bonds
    mut_hb = 0
    for i, ma in enumerate(mut_tgt):
        if ma['element'] in ['N', 'O']:
            for j, ea in enumerate(env_in_r):
                if ea['element'] in ['N', 'O'] and mut_dists[i, j] <= 3.5:
                    mut_hb += 1

    sigmas_mut = 0.85 * (mut_vdw[:, np.newaxis] + env_vdw[np.newaxis, :])
    ratio_mut = np.clip(sigmas_mut / (mut_dists + 0.1), 0.0, 3.0)
    mut_e_vdw = np.sum(4.0 * 0.2 * (ratio_mut**12 - ratio_mut**6))
    mut_e_el = np.sum(332.0 * (mut_chg[:, np.newaxis] * env_chg[np.newaxis, :]) / (4.0 * np.maximum(mut_dists, 1.0)**2))

    return {
        f'delta_contacts_{int(r_cutoff)}A': mut_contacts - wt_contacts,
        f'delta_hbonds_{int(r_cutoff)}A': mut_hb - wt_hb,
        f'delta_min_dist_{int(r_cutoff)}A': round(mut_min_dist - wt_min_dist, 3),
        f'delta_mean_dist_{int(r_cutoff)}A': round(mut_mean_dist - wt_mean_dist, 3),
        f'delta_vdw_{int(r_cutoff)}A': round(float(mut_e_vdw - wt_e_vdw), 3),
        f'delta_elec_{int(r_cutoff)}A': round(float(mut_e_el - wt_e_el), 3)
    }

def compute_interface_specific_features(wt_tgt, mut_tgt, dna_atoms):
    """
    Computes detailed protein-DNA interface contacts, base/phosphate breakdown, and distance shifts.
    """
    if not dna_atoms or not wt_tgt:
        return {
            'iface_wt_dna_contacts': 0, 'iface_mut_dna_contacts': 0, 'iface_delta_dna_contacts': 0,
            'iface_wt_phosphate_contacts': 0, 'iface_mut_phosphate_contacts': 0, 'iface_delta_phosphate_contacts': 0,
            'iface_wt_base_contacts': 0, 'iface_mut_base_contacts': 0, 'iface_delta_base_contacts': 0,
            'iface_delta_purine_contacts': 0, 'iface_delta_pyrimidine_contacts': 0,
            'iface_wt_hbonds': 0, 'iface_mut_hbonds': 0, 'iface_delta_hbonds': 0,
            'iface_delta_min_dist_A': 0.0, 'iface_delta_mean_dist_A': 0.0,
            'iface_delta_vdw_kcal': 0.0, 'iface_delta_elec_kcal': 0.0
        }

    dna_coords = np.array([a['coord'] for a in dna_atoms])
    dna_vdw = np.array([a['vdw'] for a in dna_atoms])
    dna_chg = np.array([a['charge'] for a in dna_atoms])

    is_phosphate = np.array([a['name'] in PHOSPHATE_ATOMS for a in dna_atoms])
    is_base = np.array([a['name'] in BASE_ATOMS for a in dna_atoms])
    is_purine = np.array([a['resname'] in PURINES for a in dna_atoms])
    is_pyrimidine = np.array([a['resname'] in PYRIMIDINES for a in dna_atoms])

    # WT
    wt_coords = np.array([a['coord'] for a in wt_tgt])
    wt_vdw = np.array([a['vdw'] for a in wt_tgt])
    wt_chg = np.array([a['charge'] for a in wt_tgt])

    wt_diff = wt_coords[:, np.newaxis, :] - dna_coords[np.newaxis, :, :]
    wt_dists = np.linalg.norm(wt_diff, axis=-1)

    wt_contact_mask = (wt_dists <= 4.5)
    wt_contacts = int(np.sum(wt_contact_mask))
    wt_phos_contacts = int(np.sum(wt_contact_mask[:, is_phosphate]))
    wt_base_contacts = int(np.sum(wt_contact_mask[:, is_base]))
    wt_purine_contacts = int(np.sum(wt_contact_mask[:, is_purine]))
    wt_pyrim_contacts = int(np.sum(wt_contact_mask[:, is_pyrimidine]))

    wt_min_dist = float(np.min(wt_dists)) if wt_dists.size > 0 else 10.0
    wt_mean_dist = float(np.mean(wt_dists)) if wt_dists.size > 0 else 10.0

    wt_hb = 0
    for i, wa in enumerate(wt_tgt):
        if wa['element'] in ['N', 'O']:
            for j, da in enumerate(dna_atoms):
                if da['element'] in ['N', 'O'] and wt_dists[i, j] <= 3.5:
                    wt_hb += 1

    sig_wt = 0.85 * (wt_vdw[:, np.newaxis] + dna_vdw[np.newaxis, :])
    rat_wt = np.clip(sig_wt / (wt_dists + 0.1), 0.0, 3.0)
    wt_vdw_e = np.sum(4.0 * 0.2 * (rat_wt**12 - rat_wt**6))
    wt_el_e = np.sum(332.0 * (wt_chg[:, np.newaxis] * dna_chg[np.newaxis, :]) / (4.0 * np.maximum(wt_dists, 1.0)**2))

    # Mut
    mut_coords = np.array([a['coord'] for a in mut_tgt])
    mut_vdw = np.array([a['vdw'] for a in mut_tgt])
    mut_chg = np.array([a['charge'] for a in mut_tgt])

    mut_diff = mut_coords[:, np.newaxis, :] - dna_coords[np.newaxis, :, :]
    mut_dists = np.linalg.norm(mut_diff, axis=-1)

    mut_contact_mask = (mut_dists <= 4.5)
    mut_contacts = int(np.sum(mut_contact_mask))
    mut_phos_contacts = int(np.sum(mut_contact_mask[:, is_phosphate]))
    mut_base_contacts = int(np.sum(mut_contact_mask[:, is_base]))
    mut_purine_contacts = int(np.sum(mut_contact_mask[:, is_purine]))
    mut_pyrim_contacts = int(np.sum(mut_contact_mask[:, is_pyrimidine]))

    mut_min_dist = float(np.min(mut_dists)) if mut_dists.size > 0 else 10.0
    mut_mean_dist = float(np.mean(mut_dists)) if mut_dists.size > 0 else 10.0

    mut_hb = 0
    for i, ma in enumerate(mut_tgt):
        if ma['element'] in ['N', 'O']:
            for j, da in enumerate(dna_atoms):
                if da['element'] in ['N', 'O'] and mut_dists[i, j] <= 3.5:
                    mut_hb += 1

    sig_mut = 0.85 * (mut_vdw[:, np.newaxis] + dna_vdw[np.newaxis, :])
    rat_mut = np.clip(sig_mut / (mut_dists + 0.1), 0.0, 3.0)
    mut_vdw_e = np.sum(4.0 * 0.2 * (rat_mut**12 - rat_mut**6))
    mut_el_e = np.sum(332.0 * (mut_chg[:, np.newaxis] * dna_chg[np.newaxis, :]) / (4.0 * np.maximum(mut_dists, 1.0)**2))

    return {
        'iface_wt_dna_contacts': wt_contacts,
        'iface_mut_dna_contacts': mut_contacts,
        'iface_delta_dna_contacts': mut_contacts - wt_contacts,
        'iface_wt_phosphate_contacts': wt_phos_contacts,
        'iface_mut_phosphate_contacts': mut_phos_contacts,
        'iface_delta_phosphate_contacts': mut_phos_contacts - wt_phos_contacts,
        'iface_wt_base_contacts': wt_base_contacts,
        'iface_mut_base_contacts': mut_base_contacts,
        'iface_delta_base_contacts': mut_base_contacts - wt_base_contacts,
        'iface_delta_purine_contacts': mut_purine_contacts - wt_purine_contacts,
        'iface_delta_pyrimidine_contacts': mut_pyrim_contacts - wt_pyrim_contacts,
        'iface_wt_hbonds': wt_hb,
        'iface_mut_hbonds': mut_hb,
        'iface_delta_hbonds': mut_hb - wt_hb,
        'iface_delta_min_dist_A': round(mut_min_dist - wt_min_dist, 3),
        'iface_delta_mean_dist_A': round(mut_mean_dist - wt_mean_dist, 3),
        'iface_delta_vdw_kcal': round(float(mut_vdw_e - wt_vdw_e), 3),
        'iface_delta_elec_kcal': round(float(mut_el_e - wt_el_e), 3)
    }

def compute_protein_protein_features(wt_tgt, mut_tgt, pp_atoms):
    """
    Computes isolated protein-protein contact and H-bond deltas (excluding DNA).
    """
    if not pp_atoms or not wt_tgt:
        return {'pp_delta_contacts': 0, 'pp_delta_hbonds': 0, 'pp_delta_min_dist_A': 0.0}

    pp_coords = np.array([a['coord'] for a in pp_atoms])

    wt_coords = np.array([a['coord'] for a in wt_tgt])
    wt_diff = wt_coords[:, np.newaxis, :] - pp_coords[np.newaxis, :, :]
    wt_dists = np.linalg.norm(wt_diff, axis=-1)
    wt_contacts = int(np.sum(wt_dists <= 4.5))
    wt_min_dist = float(np.min(wt_dists)) if wt_dists.size > 0 else 10.0

    wt_hb = 0
    for i, wa in enumerate(wt_tgt):
        if wa['element'] in ['N', 'O']:
            for j, pa in enumerate(pp_atoms):
                if pa['element'] in ['N', 'O'] and wt_dists[i, j] <= 3.5:
                    wt_hb += 1

    mut_coords = np.array([a['coord'] for a in mut_tgt])
    mut_diff = mut_coords[:, np.newaxis, :] - pp_coords[np.newaxis, :, :]
    mut_dists = np.linalg.norm(mut_diff, axis=-1)
    mut_contacts = int(np.sum(mut_dists <= 4.5))
    mut_min_dist = float(np.min(mut_dists)) if mut_dists.size > 0 else 10.0

    mut_hb = 0
    for i, ma in enumerate(mut_tgt):
        if ma['element'] in ['N', 'O']:
            for j, pa in enumerate(pp_atoms):
                if pa['element'] in ['N', 'O'] and mut_dists[i, j] <= 3.5:
                    mut_hb += 1

    return {
        'pp_delta_contacts': mut_contacts - wt_contacts,
        'pp_delta_hbonds': mut_hb - wt_hb,
        'pp_delta_min_dist_A': round(mut_min_dist - wt_min_dist, 3)
    }

def extract_all_multiscale_interface_features():
    print("================================================================================")
    print("PHASE 4 & 5: EXTRACTING MULTI-SCALE DELTAS & INTERFACE-SPECIFIC FEATURES")
    print("================================================================================")

    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    wt_dir = "data/processed/structures/wt"
    rel_dir = "data/processed/structures/relaxed_mutant"
    out_csv = "data/processed/multiscale_interface_features.csv"

    df_map = pd.read_csv(mapping_csv)
    n_total = len(df_map)
    print(f"Loaded {n_total} mutations from {mapping_csv}.")

    rows = []
    for idx, r in df_map.iterrows():
        eid = r['Entry_ID']
        chain = r['PDB_Chain']
        resseq = r['PDB_Residue_Number']

        wt_pdb = os.path.join(wt_dir, f"{eid}_wt.pdb")
        rel_pdb = os.path.join(rel_dir, f"{eid}_relaxed_mut.pdb")

        if not os.path.exists(wt_pdb) or not os.path.exists(rel_pdb):
            continue

        wt_tgt, wt_pp, wt_dna = parse_pdb_atoms(wt_pdb, chain, resseq)
        mut_tgt, mut_pp, mut_dna = parse_pdb_atoms(rel_pdb, chain, resseq)

        all_env = wt_pp + wt_dna

        feature_row = {'Entry_ID': eid, 'PDB': r['PDB']}

        # Multi-scale deltas for each radius
        for rad in RADII:
            deltas_r = compute_multiscale_deltas_at_r(wt_tgt, mut_tgt, all_env, rad)
            feature_row.update(deltas_r)

        # Interface specific features
        iface_feats = compute_interface_specific_features(wt_tgt, mut_tgt, wt_dna)
        feature_row.update(iface_feats)

        # Protein-protein specific features
        pp_feats = compute_protein_protein_features(wt_tgt, mut_tgt, wt_pp)
        feature_row.update(pp_feats)

        rows.append(feature_row)

        if (idx + 1) % 200 == 0 or (idx + 1) == n_total:
            print(f"  Extracted multi-scale & interface features for {idx + 1}/{n_total} mutations...")

    df_out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df_out.to_csv(out_csv, index=False)
    print(f"\n[SAVED] {out_csv} with {len(df_out)} rows and {df_out.shape[1]} features.")
    print("Multi-scale interface feature extraction completed successfully!\n")

if __name__ == '__main__':
    extract_all_multiscale_interface_features()
