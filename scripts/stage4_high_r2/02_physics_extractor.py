"""
Stage 4 - Step 2: Physics Feature Extractor
============================================
Calculates atomic-level structural physics descriptors using BioPython:
  1. H-bond network deltas (prot-prot, prot-dna, dna-dna)
  2. Salt-bridge network deltas (created, destroyed, repositioned)
  3. Local packing, cavity volume proxies, and contact order
  4. SASA proxy (buried surface area change)
  5. Coulomb electrostatic potential and pKa shift proxies
  6. Base-stacking overlap proxies

Outputs:
  data/unified_2026/stage4/physics/{mutation_id}_physics.json
  data/unified_2026/stage4/physics/physics_features.parquet
  data/unified_2026/stage4/physics/physics_features.csv
"""

import os
import sys
import json
import math
import argparse
import numpy as np
import pandas as pd
from Bio.PDB import PDBParser

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

DNA_RESIDUES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

POSITIVE_RESIDUES = {'ARG', 'LYS', 'HIS'}
NEGATIVE_RESIDUES = {'ASP', 'GLU'}
TITRATABLE_RESIDUES = {'ASP', 'GLU', 'HIS', 'LYS', 'ARG', 'CYS', 'TYR'}
HYDROPHOBIC_RESIDUES = {'ALA', 'VAL', 'LEU', 'ILE', 'MET', 'PHE', 'TRP', 'PRO'}
AROMATIC_RESIDUES = {'PHE', 'TYR', 'TRP', 'HIS'}

DONOR_ATOM_NAMES = {'N', 'NE', 'NH1', 'NH2', 'NZ', 'ND1', 'NE2', 'NE1', 'ND2', 'OG', 'OG1', 'OH', 'SG'}
ACCEPTOR_ATOM_NAMES = {'O', 'OD1', 'OD2', 'OE1', 'OE2', 'OG', 'OG1', 'OH', 'ND1', 'NE2', 'O1P', 'O2P', 'OP1', 'OP2', 'O3\'', 'O4\'', 'O5\''}

def parse_atoms(structure, center, radius=14.0):
    """Extracts all heavy atoms within radius Å from center (first model only)."""
    atoms = []
    # Only process first model to prevent duplicating atoms in NMR multi-model structures
    try:
        model = next(iter(structure))
    except StopIteration:
        return atoms

    for chain in model:
        c_id = chain.id
        for res in chain:
            resname = res.resname.strip().upper()
            is_dna = (resname in DNA_RESIDUES or res.id[0].startswith('H_D'))
            resseq = res.id[1]
            for atom in res.get_atoms():
                elem = atom.element.upper() if atom.element else atom.get_name()[0].upper()
                if elem == 'H':
                    continue
                coord = atom.get_coord()
                d = np.linalg.norm(coord - center)
                if d <= radius:
                    atoms.append({
                        'name': atom.get_name().strip(),
                        'elem': elem,
                        'coord': coord,
                        'resname': resname,
                        'chain': c_id,
                        'resseq': resseq,
                        'is_dna': is_dna,
                        'dist': d
                    })
    return atoms

def compute_hbond_network(atoms, cutoff=3.5):
    """Computes H-bonds: Donor N/O to Acceptor N/O within cutoff Å."""
    hbonds = []
    prot_prot = 0
    prot_dna = 0
    dna_dna = 0

    n_atoms = len(atoms)
    for i in range(n_atoms):
        a1 = atoms[i]
        if a1['elem'] not in ['N', 'O', 'S']:
            continue
        is_don = a1['name'] in DONOR_ATOM_NAMES or a1['elem'] == 'N'
        if not is_don:
            continue

        for j in range(i + 1, n_atoms):
            a2 = atoms[j]
            if a2['elem'] not in ['N', 'O', 'S']:
                continue
            # Must be different residue
            if a1['chain'] == a2['chain'] and a1['resseq'] == a2['resseq']:
                continue

            is_acc = a2['name'] in ACCEPTOR_ATOM_NAMES or a2['elem'] == 'O'
            if not is_acc:
                continue

            d = np.linalg.norm(a1['coord'] - a2['coord'])
            if d <= cutoff:
                pair_type = 'prot_prot'
                if a1['is_dna'] and a2['is_dna']:
                    dna_dna += 1
                    pair_type = 'dna_dna'
                elif a1['is_dna'] or a2['is_dna']:
                    prot_dna += 1
                    pair_type = 'prot_dna'
                else:
                    prot_prot += 1

                hbonds.append({
                    'res1': f"{a1['chain']}_{a1['resseq']}_{a1['resname']}",
                    'res2': f"{a2['chain']}_{a2['resseq']}_{a2['resname']}",
                    'atom1': a1['name'],
                    'atom2': a2['name'],
                    'dist': float(d),
                    'type': pair_type
                })
    return {
        'total_hbonds': len(hbonds),
        'prot_prot_hbonds': prot_prot,
        'prot_dna_hbonds': prot_dna,
        'dna_dna_hbonds': dna_dna,
        'hbonds': hbonds
    }

def compute_salt_bridges(atoms, cutoff=4.0):
    """Computes salt bridges: positive (Arg, Lys, His) to negative (Asp, Glu, DNA phosphate)."""
    bridges = []
    pos_atoms = [a for a in atoms if a['resname'] in POSITIVE_RESIDUES and a['name'] in {'NZ', 'NH1', 'NH2', 'NE', 'ND1', 'NE2'}]
    neg_atoms = [a for a in atoms if (a['resname'] in NEGATIVE_RESIDUES and a['name'] in {'OD1', 'OD2', 'OE1', 'OE2'}) or
                                     (a['is_dna'] and a['name'] in {'OP1', 'OP2', 'O1P', 'O2P'})]

    for p in pos_atoms:
        for n in neg_atoms:
            if p['chain'] == n['chain'] and p['resseq'] == n['resseq']:
                continue
            d = np.linalg.norm(p['coord'] - n['coord'])
            if d <= cutoff:
                bridges.append({
                    'pos_res': f"{p['chain']}_{p['resseq']}_{p['resname']}",
                    'neg_res': f"{n['chain']}_{n['resseq']}_{n['resname']}",
                    'dist': float(d),
                    'is_dna_bridge': n['is_dna']
                })
    return {
        'total_salt_bridges': len(bridges),
        'dna_salt_bridges': sum(1 for b in bridges if b['is_dna_bridge']),
        'prot_salt_bridges': sum(1 for b in bridges if not b['is_dna_bridge']),
        'bridges': bridges
    }

def compute_packing_and_geometry(atoms, center):
    """Calculates neighbor packing, cavity volume proxy, and SASA proxy."""
    if not atoms:
        return {
            'neighbor_count_5A': 0, 'neighbor_count_8A': 0, 'neighbor_count_12A': 0,
            'cavity_volume_proxy': 0.0, 'sasa_proxy': 0.0, 'hydrophobic_density': 0.0,
            'contact_order': 0.0
        }

    coords = np.array([a['coord'] for a in atoms])
    dists = np.linalg.norm(coords - center, axis=1)

    n5 = int(np.sum(dists <= 5.0))
    n8 = int(np.sum(dists <= 8.0))
    n12 = int(np.sum(dists <= 12.0))

    # Cavity volume proxy: empty sphere volume fraction in 6A shell
    shell_vol = (4.0 / 3.0) * math.pi * (6.0 ** 3)
    atom_vol = n5 * (4.0 / 3.0) * math.pi * (1.7 ** 3)
    cavity_vol = max(0.0, shell_vol - atom_vol)

    # SASA proxy: inverse packing
    sasa = 1.0 / (1.0 + n5)

    # Hydrophobic packing
    hydro_coords = [a['coord'] for a in atoms if a['resname'] in HYDROPHOBIC_RESIDUES]
    hydro_density = len(hydro_coords) / (1.0 + n8)

    # Sequence separation contact order (for protein residues)
    prot_resseqs = [a['resseq'] for a in atoms if not a['is_dna']]
    if len(prot_resseqs) > 1:
        seq_diffs = []
        for i in range(len(prot_resseqs)):
            for j in range(i + 1, len(prot_resseqs)):
                if abs(prot_resseqs[i] - prot_resseqs[j]) > 0:
                    seq_diffs.append(abs(prot_resseqs[i] - prot_resseqs[j]))
        contact_order = float(np.mean(seq_diffs)) if seq_diffs else 0.0
    else:
        contact_order = 0.0

    return {
        'neighbor_count_5A': n5,
        'neighbor_count_8A': n8,
        'neighbor_count_12A': n12,
        'cavity_volume_proxy': float(cavity_vol),
        'sasa_proxy': float(sasa),
        'hydrophobic_density': float(hydro_density),
        'contact_order': float(contact_order)
    }

def compute_electrostatics_and_pka(atoms, center):
    """Calculates Coulomb potential sum and local titratable environment."""
    if not atoms:
        return {
            'coulomb_potential': 0.0, 'charge_env_score': 0.0,
            'titratable_count_8A': 0, 'pka_shift_proxy': 0.0
        }

    coulomb_sum = 0.0
    pos_count = 0
    neg_count = 0
    titratable = 0

    for a in atoms:
        d = np.linalg.norm(a['coord'] - center)
        if d <= 8.0:
            resname = a['resname']
            if resname in TITRATABLE_RESIDUES:
                titratable += 1
            q = 0.0
            if resname in POSITIVE_RESIDUES:
                q = 1.0
                pos_count += 1
            elif resname in NEGATIVE_RESIDUES or (a['is_dna'] and a['name'] in {'OP1', 'OP2', 'O1P', 'O2P'}):
                q = -1.0
                neg_count += 1

            if abs(q) > 0:
                dist_safe = max(d, 1.5)
                coulomb_sum += (q / dist_safe)

    charge_env = pos_count - neg_count
    # Local negative environment raises pKa of base, positive lowers it
    pka_shift = float(neg_count * 0.2 - pos_count * 0.2)

    return {
        'coulomb_potential': float(coulomb_sum),
        'charge_env_score': float(charge_env),
        'titratable_count_8A': titratable,
        'pka_shift_proxy': float(pka_shift)
    }

def compute_base_stacking(atoms, center):
    """Measures aromatic/base stacking density within 6A."""
    aromatic_atoms = [a for a in atoms if (a['is_dna'] and a['name'] in {'N1', 'C2', 'N3', 'C4', 'C5', 'C6', 'N7', 'C8', 'N9'}) or
                                          (not a['is_dna'] and a['resname'] in AROMATIC_RESIDUES and a['name'].startswith('C') and a['name'] not in {'CA', 'CB', 'C'})]
    if len(aromatic_atoms) < 2:
        return {'stacking_score': 0.0}

    # Count pairs with distance between 3.2A and 4.2A
    stack_pairs = 0
    coords = [a['coord'] for a in aromatic_atoms]
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            d = np.linalg.norm(coords[i] - coords[j])
            if 3.2 <= d <= 4.2:
                stack_pairs += 1
    return {'stacking_score': float(stack_pairs)}

def extract_physics_for_mutation(row, parser):
    """Extracts all physics features for WT and MUT and computes delta."""
    mid = row['mutation_id']
    wt_path = row.get('wt_pdb_path')
    mut_path = row.get('mut_pdb_path')

    res_empty = {
        'mutation_id': mid,
        'wt_hbonds': 0, 'mut_hbonds': 0, 'delta_hbonds': 0,
        'wt_prot_dna_hbonds': 0, 'mut_prot_dna_hbonds': 0, 'delta_prot_dna_hbonds': 0,
        'wt_salt_bridges': 0, 'mut_salt_bridges': 0, 'delta_salt_bridges': 0,
        'salt_bridge_created': 0, 'salt_bridge_destroyed': 0,
        'wt_packing_density': 0, 'mut_packing_density': 0, 'delta_packing_density': 0,
        'wt_cavity_vol': 0.0, 'mut_cavity_vol': 0.0, 'delta_cavity_vol': 0.0,
        'wt_sasa_proxy': 0.0, 'mut_sasa_proxy': 0.0, 'delta_sasa_proxy': 0.0,
        'wt_coulomb': 0.0, 'mut_coulomb': 0.0, 'delta_coulomb': 0.0,
        'wt_pka_shift': 0.0, 'mut_pka_shift': 0.0, 'delta_pka_shift': 0.0,
        'wt_stacking': 0.0, 'mut_stacking': 0.0, 'delta_stacking': 0.0,
        'wt_contact_order': 0.0, 'mut_contact_order': 0.0, 'delta_contact_order': 0.0,
        'charge_reversal_flag': int(abs(row.get('delta_charge', 0)) >= 2) if 'delta_charge' in row else 0
    }

    if not isinstance(wt_path, str) or not os.path.exists(wt_path):
        return res_empty

    try:
        wt_s = parser.get_structure('wt', wt_path)
    except Exception:
        return res_empty

    # Find center
    chain_id = str(row.get('chain_id', ''))
    resnum = int(row.get('resnum', 0))
    center = None
    for model in wt_s:
        if chain_id in model and resnum in model[chain_id] and 'CA' in model[chain_id][resnum]:
            center = model[chain_id][resnum]['CA'].get_coord()
            break
        for c in model:
            if resnum in c and 'CA' in c[resnum]:
                center = c[resnum]['CA'].get_coord()
                break
        if center is not None:
            break

    if center is None:
        center = np.zeros(3)

    wt_atoms = parse_atoms(wt_s, center, radius=14.0)
    wt_hb = compute_hbond_network(wt_atoms)
    wt_sb = compute_salt_bridges(wt_atoms)
    wt_pk = compute_packing_and_geometry(wt_atoms, center)
    wt_el = compute_electrostatics_and_pka(wt_atoms, center)
    wt_st = compute_base_stacking(wt_atoms, center)

    if isinstance(mut_path, str) and os.path.exists(mut_path):
        try:
            mut_s = parser.get_structure('mut', mut_path)
            mut_atoms = parse_atoms(mut_s, center, radius=14.0)
            mut_hb = compute_hbond_network(mut_atoms)
            mut_sb = compute_salt_bridges(mut_atoms)
            mut_pk = compute_packing_and_geometry(mut_atoms, center)
            mut_el = compute_electrostatics_and_pka(mut_atoms, center)
            mut_st = compute_base_stacking(mut_atoms, center)
        except Exception:
            mut_hb, mut_sb, mut_pk, mut_el, mut_st = wt_hb, wt_sb, wt_pk, wt_el, wt_st
    else:
        mut_hb, mut_sb, mut_pk, mut_el, mut_st = wt_hb, wt_sb, wt_pk, wt_el, wt_st

    # Salt bridge flags
    sb_created = int(mut_sb['total_salt_bridges'] > wt_sb['total_salt_bridges'])
    sb_destroyed = int(mut_sb['total_salt_bridges'] < wt_sb['total_salt_bridges'])

    return {
        'mutation_id': mid,
        'wt_hbonds': wt_hb['total_hbonds'],
        'mut_hbonds': mut_hb['total_hbonds'],
        'delta_hbonds': mut_hb['total_hbonds'] - wt_hb['total_hbonds'],
        'wt_prot_dna_hbonds': wt_hb['prot_dna_hbonds'],
        'mut_prot_dna_hbonds': mut_hb['prot_dna_hbonds'],
        'delta_prot_dna_hbonds': mut_hb['prot_dna_hbonds'] - wt_hb['prot_dna_hbonds'],
        'wt_salt_bridges': wt_sb['total_salt_bridges'],
        'mut_salt_bridges': mut_sb['total_salt_bridges'],
        'delta_salt_bridges': mut_sb['total_salt_bridges'] - wt_sb['total_salt_bridges'],
        'salt_bridge_created': sb_created,
        'salt_bridge_destroyed': sb_destroyed,
        'wt_packing_density': wt_pk['neighbor_count_8A'],
        'mut_packing_density': mut_pk['neighbor_count_8A'],
        'delta_packing_density': mut_pk['neighbor_count_8A'] - wt_pk['neighbor_count_8A'],
        'wt_cavity_vol': wt_pk['cavity_volume_proxy'],
        'mut_cavity_vol': mut_pk['cavity_volume_proxy'],
        'delta_cavity_vol': mut_pk['cavity_volume_proxy'] - wt_pk['cavity_volume_proxy'],
        'wt_sasa_proxy': wt_pk['sasa_proxy'],
        'mut_sasa_proxy': mut_pk['sasa_proxy'],
        'delta_sasa_proxy': mut_pk['sasa_proxy'] - wt_pk['sasa_proxy'],
        'wt_coulomb': wt_el['coulomb_potential'],
        'mut_coulomb': mut_el['coulomb_potential'],
        'delta_coulomb': mut_el['coulomb_potential'] - wt_el['coulomb_potential'],
        'wt_pka_shift': wt_el['pka_shift_proxy'],
        'mut_pka_shift': mut_el['pka_shift_proxy'],
        'delta_pka_shift': mut_el['pka_shift_proxy'] - wt_el['pka_shift_proxy'],
        'wt_stacking': wt_st['stacking_score'],
        'mut_stacking': mut_st['stacking_score'],
        'delta_stacking': mut_st['stacking_score'] - wt_st['stacking_score'],
        'wt_contact_order': wt_pk['contact_order'],
        'mut_contact_order': mut_pk['contact_order'],
        'delta_contact_order': mut_pk['contact_order'] - wt_pk['contact_order']
    }

def main():
    print("=" * 80)
    print("STAGE 4 - STEP 2: PHYSICS FEATURE EXTRACTOR")
    print("=" * 80)

    manifest_path = "data/unified_2026/stage4/manifests/structure_map.parquet"
    out_dir = "data/unified_2026/stage4/physics"
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(manifest_path):
        print(f"Error: {manifest_path} not found.")
        sys.exit(1)

    df_map = pd.read_parquet(manifest_path)
    print(f"Extracting physics features for {len(df_map)} mutations...")

    parser = PDBParser(QUIET=True)
    records = []
    total = len(df_map)

    for idx, row in df_map.iterrows():
        json_path = os.path.join(out_dir, f"{row['mutation_id']}_physics.json")
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                feat = json.load(f)
            records.append(feat)
            if (idx + 1) % 200 == 0 or (idx + 1) == total:
                print(f"[{idx+1}/{total}] Loaded cached physics features")
            continue

        feat = extract_physics_for_mutation(row, parser)
        records.append(feat)

        # Save individual json
        with open(json_path, 'w') as f:
            json.dump(feat, f, indent=2)

        if (idx + 1) % 200 == 0 or (idx + 1) == total:
            print(f"[{idx+1}/{total}] Computed physics features")

    df_phys = pd.DataFrame(records)
    out_parquet = os.path.join(out_dir, "physics_features.parquet")
    out_csv = os.path.join(out_dir, "physics_features.csv")
    df_phys.to_parquet(out_parquet, index=False)
    df_phys.to_csv(out_csv, index=False)

    print("\n" + "=" * 80)
    print("PHYSICS FEATURE SUMMARY")
    print("=" * 80)
    print(f"Total mutations processed: {len(df_phys)}")
    print(f"Features extracted ({len(df_phys.columns) - 1} physical descriptors):")
    print(list(df_phys.columns[1:]))
    print(f"\nSaved to:\n  {out_parquet}\n  {out_csv}")
    print("=" * 80)

if __name__ == '__main__':
    main()
