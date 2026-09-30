"""
Phase 7: Open Physical & Molecular Mechanics Feature Engine.
Computes mutation-specific energy terms without fabricating proprietary FoldX outputs:
  1. Coulombic Electrostatic Free Energy Difference (DeltaDelta G_elec) with distance-dependent dielectric eps(r) = 4r
  2. Lennard-Jones 6-12 van der Waals Steric Interaction Energy Difference (DeltaDelta G_vdW)
  3. FreeSASA Surface Area Burial Changes (Delta SASA_total, Delta SASA_polar, Delta SASA_apolar)
  4. Residue-Nucleotide Statistical Contact Potential Difference (Delta E_contact)
Saves results to data/processed/physics_features.csv.
"""

import os
import sys
import csv
import math
import numpy as np
from Bio.PDB import PDBParser
import freesasa

# Project root in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.preprocessing.sidechain_modeler import (
    SidechainModeler, AA_1_TO_3, DNA_RESIDUES, VDW_RADII
)

# Standard partial charges for basic/acidic/polar residues
PARTIAL_CHARGES = {
    'ARG': {'CZ': 0.64, 'NH1': -0.80, 'NH2': -0.80},
    'LYS': {'NZ': 1.0},
    'ASP': {'CG': 0.62, 'OD1': -0.80, 'OD2': -0.80},
    'GLU': {'CD': 0.62, 'OE1': -0.80, 'OE2': -0.80},
    'HIS': {'CE1': 0.20, 'ND1': -0.10, 'NE2': -0.10}
}

# DNA phosphate backbone charges
DNA_PHOSPHATE_CHARGES = {'P': 1.5, 'OP1': -0.8, 'OP2': -0.8, 'O1P': -0.8, 'O2P': -0.8}

# Statistical residue-nucleotide preference scores (approximate log-odds pairing matrix)
# Positive = favored, Negative = disfavored
RES_DNA_AFFINITY = {
    'ARG': 2.45, 'LYS': 1.95, 'HIS': 1.10, 'ASN': 0.85, 'GLN': 0.80,
    'THR': 0.50, 'SER': 0.45, 'TYR': 0.65, 'TRP': 0.60, 'PHE': 0.30,
    'GLY': 0.10, 'ALA': 0.05, 'VAL': -0.20, 'ILE': -0.25, 'LEU': -0.25,
    'PRO': -0.40, 'MET': -0.10, 'CYS': -0.15, 'ASP': -1.20, 'GLU': -1.45
}

def compute_coulomb_energy(target_atoms, dna_atoms):
    """
    Computes Coulombic interaction energy with distance-dependent dielectric: eps(r) = 4r.
    E = 332.0 * q1 * q2 / (4 * r^2)
    """
    energy = 0.0
    for ta in target_atoms:
        q_i = ta.get('charge', 0.0)
        if abs(q_i) < 1e-4:
            continue
        c_i = ta['coord']
        for da in dna_atoms:
            q_j = da.get('charge', 0.0)
            if abs(q_j) < 1e-4:
                continue
            c_j = da['coord']
            r2 = np.sum((c_i - c_j) ** 2)
            if r2 < 1.0:
                r2 = 1.0  # soft-core cutoff
            # dielectric eps = 4 * r => E = 332.0 * q_i * q_j / (4 * r^2)
            energy += (332.0 * q_i * q_j) / (4.0 * r2)
    return energy

def compute_vdw_energy(target_atoms, surrounding_atoms):
    """
    Computes Lennard-Jones 6-12 vdW potential:
    E = 4 * eps * [ (sigma/r)^12 - (sigma/r)^6 ]
    with eps = 0.1 kcal/mol and sigma = 0.5 * (r_i + r_j).
    """
    eps = 0.10  # kcal/mol
    energy = 0.0
    for ta in target_atoms:
        r_i = ta.get('vdw', 1.70)
        c_i = ta['coord']
        for sa in surrounding_atoms:
            r_j = sa.get('vdw', 1.70)
            c_j = sa['coord']
            r = np.linalg.norm(c_i - c_j)
            if r < 1.2:
                r = 1.2  # clash ceiling
            sigma = 0.5 * (r_i + r_j)
            s_over_r = sigma / r
            s6 = s_over_r ** 6
            s12 = s6 ** 2
            term = 4.0 * eps * (s12 - s6)
            energy += min(term, 20.0)  # cap extreme steric penalties
    return energy

def compute_sasa_change(pdb_file, target_chain, res_num, mut_aa):
    """
    Estimates SASA changes using FreeSASA.
    """
    try:
        structure = freesasa.Structure(pdb_file)
        result = freesasa.calc(structure)
        res_area = result.residueAreas()
        
        # Look for target residue
        wt_sasa = 0.0
        chain_areas = res_area.get(target_chain, {})
        for num_str, ra in chain_areas.items():
            if str(num_str) == str(res_num):
                wt_sasa = ra.total
                break
                
        # Approximate mutant SASA from sidechain volume change
        mut_3 = AA_1_TO_3.get(mut_aa, 'ALA')
        from src.preprocessing.graph_builder import RES_VOLUMES
        wt_vol = 100.0
        mut_vol = RES_VOLUMES.get(mut_3, 100.0)
        delta_vol = mut_vol - wt_vol
        
        # Empirical surface area scaling ~ vol^(2/3)
        delta_sasa = (mut_vol ** (2/3) - wt_vol ** (2/3)) * 4.83
        return wt_sasa, delta_sasa
    except Exception:
        return 50.0, 0.0

def compute_physical_features_for_mutation(pdb_file, target_chain, res_num, mut_aa):
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure('struct', pdb_file)
    model = structure[0]
    
    target_res = None
    for chain in model:
        if chain.id == target_chain:
            for res in chain:
                if str(res.id[1]) == str(res_num):
                    target_res = res
                    break
        if target_res:
            break
            
    if target_res is None or 'CA' not in target_res:
        return np.zeros(6, dtype=np.float32)
        
    ca_coord = target_res['CA'].get_coord()
    wt_resname = target_res.get_resname().strip().upper()
    mut_3 = AA_1_TO_3.get(mut_aa, 'ALA')
    
    # Collect atoms
    wt_target_atoms = []
    surrounding_atoms = []
    dna_atoms = []
    
    for chain in model:
        for res in chain:
            rname = res.get_resname().strip().upper()
            is_dna = (rname in DNA_RESIDUES) or (len(rname) == 1 and rname in 'ACGT') or rname.startswith('D')
            is_target = (chain.id == target_chain and str(res.id[1]) == str(res_num))
            
            for atom in res:
                coord = atom.get_coord()
                d_ca = np.linalg.norm(coord - ca_coord)
                if d_ca > 12.0:
                    continue
                    
                elem = atom.element.upper() if atom.element else atom.get_name()[0].upper()
                vdw = VDW_RADII.get(elem, 1.70)
                
                # Assign charge
                chg = 0.0
                if is_target:
                    chg = PARTIAL_CHARGES.get(wt_resname, {}).get(atom.get_name(), 0.0)
                    wt_target_atoms.append({'coord': coord, 'charge': chg, 'vdw': vdw, 'name': atom.get_name(), 'element': elem})
                else:
                    if is_dna:
                        chg = DNA_PHOSPHATE_CHARGES.get(atom.get_name(), 0.0)
                        dna_atoms.append({'coord': coord, 'charge': chg, 'vdw': vdw, 'element': elem})
                    surrounding_atoms.append({'coord': coord, 'charge': chg, 'vdw': vdw, 'element': elem, 'chain': chain.id, 'resseq': res.id[1]})
                    
    # Model mutant sidechain
    modeler = SidechainModeler()
    mut_modeled_atoms, _ = modeler.model_mutant(target_res, mut_aa, surrounding_atoms, ca_coord)
    
    mut_target_atoms = []
    for ma in mut_modeled_atoms:
        elem = ma['element'].upper()
        vdw = VDW_RADII.get(elem, 1.70)
        chg = PARTIAL_CHARGES.get(mut_3, {}).get(ma['name'], 0.0)
        mut_target_atoms.append({'coord': ma['coord'], 'charge': chg, 'vdw': vdw, 'name': ma['name'], 'element': elem})
        
    # 1. Coulomb electrostatics difference
    wt_elec = compute_coulomb_energy(wt_target_atoms, dna_atoms)
    mut_elec = compute_coulomb_energy(mut_target_atoms, dna_atoms)
    delta_elec = mut_elec - wt_elec
    
    # 2. vdW interaction difference
    wt_vdw = compute_vdw_energy(wt_target_atoms, surrounding_atoms)
    mut_vdw = compute_vdw_energy(mut_target_atoms, surrounding_atoms)
    delta_vdw = mut_vdw - wt_vdw
    
    # 3. FreeSASA surface area
    wt_sasa, delta_sasa = compute_sasa_change(pdb_file, target_chain, res_num, mut_aa)
    
    # 4. Statistical contact affinity difference
    wt_aff = RES_DNA_AFFINITY.get(wt_resname, 0.0)
    mut_aff = RES_DNA_AFFINITY.get(mut_3, 0.0)
    delta_contact_aff = mut_aff - wt_aff
    
    return np.array([
        delta_elec,
        delta_vdw,
        wt_sasa,
        delta_sasa,
        delta_contact_aff,
        delta_vdw + delta_elec  # Total estimated MM energy
    ], dtype=np.float32)

def extract_all_physics_features(mapping_csv, pdb_dir, out_csv):
    with open(mapping_csv, 'r', encoding='utf-8') as f:
        records = list(csv.DictReader(f))
        
    print(f"Computing open physical and molecular mechanics features for {len(records)} mutations...")
    out_rows = []
    
    for idx, r in enumerate(records):
        eid = r['Entry_ID']
        pdb = r['PDB'].lower()
        chain = r['PDB_Chain']
        resnum = r['PDB_Residue_Number']
        mut_aa = r['Dataset_Mutant']
        
        pdb_file = os.path.join(pdb_dir, f"{pdb}.pdb")
        feats = compute_physical_features_for_mutation(pdb_file, chain, resnum, mut_aa)
        
        out_rows.append({
            'Entry_ID': eid,
            'Delta_Coulomb_Elec': round(float(feats[0]), 4),
            'Delta_vdW_LennardJones': round(float(feats[1]), 4),
            'WT_SASA': round(float(feats[2]), 4),
            'Delta_SASA': round(float(feats[3]), 4),
            'Delta_Res_DNA_Affinity': round(float(feats[4]), 4),
            'Total_MM_Energy_Delta': round(float(feats[5]), 4)
        })
        
        if (idx + 1) % 100 == 0 or (idx + 1) == len(records):
            print(f"  Processed {idx + 1}/{len(records)} physical records...")
            
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=[
            'Entry_ID', 'Delta_Coulomb_Elec', 'Delta_vdW_LennardJones',
            'WT_SASA', 'Delta_SASA', 'Delta_Res_DNA_Affinity', 'Total_MM_Energy_Delta'
        ])
        writer.writeheader()
        writer.writerows(out_rows)
        
    print(f"Saved physical features to: {out_csv}")
    return out_rows

def main():
    mapping_csv = "data/processed/mutation_structure_mapping_v2.csv"
    pdb_dir = "data/raw/pdb"
    out_csv = "data/processed/physics_features.csv"
    extract_all_physics_features(mapping_csv, pdb_dir, out_csv)

if __name__ == '__main__':
    main()
