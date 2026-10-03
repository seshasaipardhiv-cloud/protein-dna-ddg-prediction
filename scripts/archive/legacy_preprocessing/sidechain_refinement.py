"""
Advanced Mutant Sidechain Refinement & Local Relaxation Engine.

Performs:
1. Verification of PDB ID, chain, residue number, WT and mutant amino acid.
2. Introduction of mutant sidechain onto fixed experimental backbone (N, CA, C, O).
3. Two-stage local structural relaxation:
   a. Coarse discrete rotamer search over canonical chi1, chi2 angles.
   b. Continuous energy minimization using scipy.optimize.minimize (L-BFGS-B)
      with buffered Lennard-Jones, Coulombic electrostatics, and dihedral torsion potentials.
4. Non-bonded steric clash resolution while strictly fixing experimental coordinates.
5. Extraction of physical metrics: severe/mild clash counts, minimum heavy-atom distance,
   local sidechain RMSD, interface contact changes, hydrogen bond changes, SASA deltas,
   electrostatic and vdW energy changes.
6. Export of WT, raw mutant, and relaxed mutant PDB structures.
"""

import os
import sys
import math
import numpy as np
import scipy.optimize as opt
from Bio.PDB import PDBParser, PDBIO, Select
import freesasa

from src.preprocessing.sidechain_modeler import (
    AA_1_TO_3, AA_3_TO_1, DNA_RESIDUES, VDW_RADII, IDEAL_SIDECHAINS,
    get_backbone_frame, rotate_around_axis
)

# Residue formal charges
RES_FORMAL_CHARGES = {
    'ARG': 1.0, 'LYS': 1.0, 'HIS': 0.1, 'ASP': -1.0, 'GLU': -1.0
}
DNA_PHOSPHATE_CHARGE = -1.0

# Atom partial charges for common atoms (AMBER-like approximations)
ATOM_PARTIAL_CHARGES = {
    'ARG': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.0, 'CD': 0.1, 'NE': -0.4, 'CZ': 0.6, 'NH1': -0.4, 'NH2': -0.4},
    'LYS': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.0, 'CD': 0.0, 'CE': 0.2, 'NZ': 0.8},
    'ASP': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': -0.1, 'CG': 0.7, 'OD1': -0.8, 'OD2': -0.8},
    'GLU': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': -0.1, 'CD': 0.7, 'OE1': -0.8, 'OE2': -0.8},
    'HIS': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.1, 'ND1': -0.3, 'CD2': 0.1, 'CE1': 0.2, 'NE2': -0.3},
    'SER': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.1, 'OG': -0.5},
    'THR': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.2, 'OG1': -0.5, 'CG2': 0.0},
    'TYR': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.0, 'CD1': 0.0, 'CD2': 0.0, 'CE1': 0.0, 'CE2': 0.0, 'CZ': 0.2, 'OH': -0.5},
    'ASN': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.55, 'OD1': -0.55, 'ND2': -0.4},
    'GLN': {'N': -0.4, 'CA': 0.0, 'C': 0.55, 'O': -0.55, 'CB': 0.0, 'CG': 0.0, 'CD': 0.55, 'OE1': -0.55, 'NE2': -0.4}
}

# Dihedral rotation atom hierarchies
# chi1: CA -> CB axis, rotates all atoms beyond CB
# chi2: CB -> CG/OG/SG axis, rotates atoms beyond CG
# chi3: CG -> CD/SD axis, rotates atoms beyond CD
# chi4: CD -> CE/NE axis, rotates atoms beyond CE/NE
CHI_DEFINITIONS = {
    'VAL': [('chi1', 'CA', 'CB', ['CG1', 'CG2'])],
    'LEU': [('chi1', 'CA', 'CB', ['CG', 'CD1', 'CD2']),
            ('chi2', 'CB', 'CG', ['CD1', 'CD2'])],
    'ILE': [('chi1', 'CA', 'CB', ['CG1', 'CG2', 'CD1']),
            ('chi2', 'CB', 'CG1', ['CD1'])],
    'SER': [('chi1', 'CA', 'CB', ['OG'])],
    'THR': [('chi1', 'CA', 'CB', ['OG1', 'CG2'])],
    'CYS': [('chi1', 'CA', 'CB', ['SG'])],
    'MET': [('chi1', 'CA', 'CB', ['CG', 'SD', 'CE']),
            ('chi2', 'CB', 'CG', ['SD', 'CE']),
            ('chi3', 'CG', 'SD', ['CE'])],
    'PHE': [('chi1', 'CA', 'CB', ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ']),
            ('chi2', 'CB', 'CG', ['CD1', 'CD2', 'CE1', 'CE2', 'CZ'])],
    'TYR': [('chi1', 'CA', 'CB', ['CG', 'CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OH']),
            ('chi2', 'CB', 'CG', ['CD1', 'CD2', 'CE1', 'CE2', 'CZ', 'OH'])],
    'TRP': [('chi1', 'CA', 'CB', ['CG', 'CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2']),
            ('chi2', 'CB', 'CG', ['CD1', 'CD2', 'NE1', 'CE2', 'CE3', 'CZ2', 'CZ3', 'CH2'])],
    'HIS': [('chi1', 'CA', 'CB', ['CG', 'ND1', 'CD2', 'CE1', 'NE2']),
            ('chi2', 'CB', 'CG', ['ND1', 'CD2', 'CE1', 'NE2'])],
    'ASP': [('chi1', 'CA', 'CB', ['CG', 'OD1', 'OD2']),
            ('chi2', 'CB', 'CG', ['OD1', 'OD2'])],
    'ASN': [('chi1', 'CA', 'CB', ['CG', 'OD1', 'ND2']),
            ('chi2', 'CB', 'CG', ['OD1', 'ND2'])],
    'GLU': [('chi1', 'CA', 'CB', ['CG', 'CD', 'OE1', 'OE2']),
            ('chi2', 'CB', 'CG', ['CD', 'OE1', 'OE2']),
            ('chi3', 'CG', 'CD', ['OE1', 'OE2'])],
    'GLN': [('chi1', 'CA', 'CB', ['CG', 'CD', 'OE1', 'NE2']),
            ('chi2', 'CB', 'CG', ['CD', 'OE1', 'NE2']),
            ('chi3', 'CG', 'CD', ['OE1', 'NE2'])],
    'LYS': [('chi1', 'CA', 'CB', ['CG', 'CD', 'CE', 'NZ']),
            ('chi2', 'CB', 'CG', ['CD', 'CE', 'NZ']),
            ('chi3', 'CG', 'CD', ['CE', 'NZ']),
            ('chi4', 'CD', 'CE', ['NZ'])],
    'ARG': [('chi1', 'CA', 'CB', ['CG', 'CD', 'NE', 'CZ', 'NH1', 'NH2']),
            ('chi2', 'CB', 'CG', ['CD', 'NE', 'CZ', 'NH1', 'NH2']),
            ('chi3', 'CG', 'CD', ['NE', 'CZ', 'NH1', 'NH2']),
            ('chi4', 'CD', 'NE', ['CZ', 'NH1', 'NH2'])],
    'PRO': [('chi1', 'CA', 'CB', ['CG', 'CD'])],
    'ALA': [],
    'GLY': []
}

def is_dna_res(resname):
    resname = resname.strip().upper()
    return resname in DNA_RESIDUES or (len(resname) == 1 and resname in 'ACGT') or resname.startswith('D')

def get_atom_charge(resname, atom_name, is_dna=False):
    if is_dna:
        if atom_name in ['P', 'OP1', 'OP2', 'O1P', 'O2P']:
            return -0.5
        return 0.0
    res_charges = ATOM_PARTIAL_CHARGES.get(resname, {})
    return res_charges.get(atom_name, 0.0)

class SidechainRefinementEngine:
    def __init__(self):
        self.parser = PDBParser(QUIET=True)

    def load_and_verify(self, pdb_file, chain_id, res_seq, expected_pdb_wt):
        """
        Loads structure, locates target residue, and verifies matching identity against expected crystal residue.
        """
        structure = self.parser.get_structure('struct', pdb_file)
        model = structure[0]
        
        target_res = None
        for chain in model:
            if chain.id == chain_id:
                for res in chain:
                    if str(res.id[1]) == str(res_seq):
                        target_res = res
                        break
            if target_res:
                break
                
        if target_res is None:
            return None, None, f"Residue {chain_id}:{res_seq} not found in {pdb_file}"

        resname_3 = target_res.get_resname().strip().upper()
        wt_from_struct = AA_3_TO_1.get(resname_3, '')
        if wt_from_struct != expected_pdb_wt.upper():
            return None, None, f"Crystal residue mismatch: expected {expected_pdb_wt}, found {wt_from_struct} ({resname_3})"

        for atom in ['N', 'CA', 'C', 'O']:
            if atom not in target_res:
                return None, None, f"Missing backbone atom {atom} in {chain_id}:{res_seq}"

        return structure, target_res, "VERIFIED"

    def extract_neighborhood(self, structure, target_res, radius=18.0):
        """
        Extracts all atoms in local neighborhood.
        Excludes bonded backbone atoms of immediate peptide neighbors (i-1 and i+1)
        from non-bonded steric evaluation to avoid spurious peptide bond clash artifacts.
        """
        ca_coord = target_res['CA'].get_coord()
        target_chain = target_res.get_parent().id
        target_seq = target_res.id[1]

        all_atoms = []
        env_atoms_for_opt = []

        for model in structure:
            for chain in model:
                c_id = chain.id
                for res in chain:
                    r_seq = res.id[1]
                    r_name = res.get_resname().strip().upper()
                    is_dna = is_dna_res(r_name)
                    is_target = (c_id == target_chain and r_seq == target_seq)

                    # Check if immediate peptide neighbor
                    is_neighbor_peptide = (c_id == target_chain and abs(r_seq - target_seq) == 1 and not is_dna)

                    for atom in res.get_atoms():
                        if atom.element == 'H':
                            continue
                        coord = atom.get_coord()
                        dist = np.linalg.norm(coord - ca_coord)
                        if dist <= radius:
                            elem = atom.element.strip().upper() if atom.element else atom.get_name()[0].upper()
                            aname = atom.get_name().strip()
                            vdw = VDW_RADII.get(elem, 1.70)
                            chg = get_atom_charge(r_name, aname, is_dna)

                            atom_dict = {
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
                            all_atoms.append(atom_dict)

                            # For optimization environment: exclude target residue atoms
                            # and exclude covalently bonded peptide backbone atoms (C of i-1, N of i+1)
                            if not is_target:
                                if is_neighbor_peptide:
                                    if r_seq == target_seq - 1 and aname in ['C', 'O']:
                                        continue  # Covalently bonded to target N
                                    if r_seq == target_seq + 1 and aname in ['N', 'HN']:
                                        continue  # Covalently bonded to target C
                                env_atoms_for_opt.append(atom_dict)

        return ca_coord, all_atoms, env_atoms_for_opt

    def build_initial_mutant_sidechain(self, target_res, mut_1letter):
        """
        Builds ideal mutant sidechain in experimental coordinate frame.
        """
        mut_3 = AA_1_TO_3.get(mut_1letter.upper(), 'ALA')
        n_coord = target_res['N'].get_coord()
        ca_coord = target_res['CA'].get_coord()
        c_coord = target_res['C'].get_coord()
        o_coord = target_res['O'].get_coord()

        bb_atoms = [
            {'name': 'N', 'element': 'N', 'coord': n_coord, 'charge': -0.4, 'vdw': 1.55},
            {'name': 'CA', 'element': 'C', 'coord': ca_coord, 'charge': 0.0, 'vdw': 1.70},
            {'name': 'C', 'element': 'C', 'coord': c_coord, 'charge': 0.55, 'vdw': 1.70},
            {'name': 'O', 'element': 'O', 'coord': o_coord, 'charge': -0.55, 'vdw': 1.52}
        ]

        if mut_3 == 'GLY':
            return bb_atoms, [], {}

        ideal_atoms = IDEAL_SIDECHAINS.get(mut_3, [])
        R = get_backbone_frame(n_coord, ca_coord, c_coord)
        if R is None:
            # Fallback identity frame
            R = np.eye(3)

        sidechain_dict = {}
        sidechain_atoms = []
        for name, elem, ideal_pt in ideal_atoms:
            exp_pt = ca_coord + R @ ideal_pt
            vdw = VDW_RADII.get(elem, 1.70)
            chg = get_atom_charge(mut_3, name, False)
            atom_info = {'name': name, 'element': elem, 'coord': exp_pt, 'charge': chg, 'vdw': vdw}
            sidechain_atoms.append(atom_info)
            sidechain_dict[name] = atom_info

        return bb_atoms, sidechain_atoms, sidechain_dict

    def apply_dihedrals(self, mut_3, ca_coord, base_sc_dict, angles):
        """
        Computes sidechain atom positions given dihedral angles chi1..chi4.
        """
        chis = CHI_DEFINITIONS.get(mut_3, [])
        if not chis or not angles:
            return {k: dict(v) for k, v in base_sc_dict.items()}

        current_dict = {k: {'name': v['name'], 'element': v['element'], 'coord': np.copy(v['coord']),
                            'charge': v['charge'], 'vdw': v['vdw']} for k, v in base_sc_dict.items()}

        for i, (chi_name, a1_name, a2_name, rotated_atoms) in enumerate(chis):
            if i >= len(angles):
                break
            angle_rad = angles[i]
            if abs(angle_rad) < 1e-4:
                continue

            # Determine axis coordinates
            if a1_name != 'CA' and a1_name not in current_dict:
                continue
            if a2_name not in current_dict:
                continue

            pt1 = ca_coord if a1_name == 'CA' else current_dict[a1_name]['coord']
            pt2 = current_dict[a2_name]['coord']
            axis = pt2 - pt1
            norm_axis = np.linalg.norm(axis)
            if norm_axis < 1e-6:
                continue

            # Rotate specified child atoms around axis passing through pt2
            for atom_name in rotated_atoms:
                if atom_name in current_dict:
                    rel_coord = current_dict[atom_name]['coord'] - pt2
                    rot_coord = rotate_around_axis(rel_coord, axis, angle_rad)
                    current_dict[atom_name]['coord'] = pt2 + rot_coord

        return current_dict

    def evaluate_energy(self, sc_dict, env_coords, env_radii, env_charges, angles=None):
        """
        Calculates buffered Lennard-Jones vdW, Coulombic electrostatics, and torsion energy.
        """
        if not sc_dict or len(env_coords) == 0:
            return 0.0, 0.0, 0.0

        sc_coords = np.array([a['coord'] for a in sc_dict.values()])
        sc_radii = np.array([a['vdw'] for a in sc_dict.values()])
        sc_charges = np.array([a['charge'] for a in sc_dict.values()])

        # Pairwise distance matrix [N_sc, N_env]
        diff = sc_coords[:, np.newaxis, :] - env_coords[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1)

        # Buffered Lennard-Jones: prevents numeric overflow and smoothly penalizes clashes
        # sigma_ij = 0.85 * (r_i + r_j)
        sigmas = 0.85 * (sc_radii[:, np.newaxis] + env_radii[np.newaxis, :])
        # Add buffer delta = 0.1 A
        ratio = sigmas / (dists + 0.1)
        # Cap ratio to avoid float overflow
        ratio = np.clip(ratio, 0.0, 3.0)
        e_vdw = np.sum(4.0 * 0.2 * (ratio**12 - ratio**6))

        # Coulombic with distance-dependent dielectric epsilon = 4.0 * r_ij
        # E = 332.0 * q_i * q_j / (4.0 * r_ij^2)
        q_prod = sc_charges[:, np.newaxis] * env_charges[np.newaxis, :]
        e_elec = np.sum(332.0 * q_prod / (4.0 * np.maximum(dists, 1.0)**2))

        # Torsion energy
        e_torsion = 0.0
        if angles is not None:
            for ang in angles:
                e_torsion += 0.5 * (1.0 - math.cos(3.0 * ang))

        return float(e_vdw), float(e_elec), float(e_torsion)

    def relax_sidechain(self, mut_3, ca_coord, base_sc_dict, env_atoms):
        """
        Performs discrete rotamer screening followed by continuous L-BFGS-B minimization.
        """
        chis = CHI_DEFINITIONS.get(mut_3, [])
        if not chis or not base_sc_dict:
            return base_sc_dict, [0.0], 0.0

        env_coords = np.array([a['coord'] for a in env_atoms], dtype=np.float32)
        env_radii = np.array([a['vdw'] for a in env_atoms], dtype=np.float32)
        env_charges = np.array([a['charge'] for a in env_atoms], dtype=np.float32)

        n_chis = len(chis)

        # Stage 1: Discrete screening
        chi1_vals = [math.radians(-60), math.radians(60), math.radians(180)]
        chi2_vals = [math.radians(-60), math.radians(60), math.radians(180)]
        if mut_3 in ['PHE', 'TYR', 'TRP', 'HIS', 'ASP', 'ASN']:
            chi2_vals = [math.radians(-90), math.radians(0), math.radians(90)]

        best_angles = [0.0] * n_chis
        best_energy = float('inf')

        # Test initial
        e_vdw, e_el, e_tor = self.evaluate_energy(base_sc_dict, env_coords, env_radii, env_charges, best_angles)
        best_energy = e_vdw + e_el + e_tor

        # Screen grid
        cand_list = []
        if n_chis == 1:
            cand_list = [[c1] for c1 in chi1_vals]
        elif n_chis >= 2:
            for c1 in chi1_vals:
                for c2 in chi2_vals:
                    angles = [c1, c2] + [0.0] * (n_chis - 2)
                    cand_list.append(angles)

        for cand in cand_list:
            sc_cand = self.apply_dihedrals(mut_3, ca_coord, base_sc_dict, cand)
            e_v, e_e, e_t = self.evaluate_energy(sc_cand, env_coords, env_radii, env_charges, cand)
            tot_e = e_v + e_e + e_t
            if tot_e < best_energy:
                best_energy = tot_e
                best_angles = cand

        # Stage 2: Continuous L-BFGS-B optimization
        def objective(x):
            sc_opt = self.apply_dihedrals(mut_3, ca_coord, base_sc_dict, x)
            ev, ee, et = self.evaluate_energy(sc_opt, env_coords, env_radii, env_charges, x)
            return ev + ee + et

        bounds = [(-math.pi, math.pi)] * n_chis
        try:
            res = opt.minimize(objective, best_angles, method='L-BFGS-B', bounds=bounds,
                               options={'maxiter': 25, 'ftol': 1e-4})
            final_angles = res.x.tolist()
        except Exception:
            final_angles = best_angles

        relaxed_sc_dict = self.apply_dihedrals(mut_3, ca_coord, base_sc_dict, final_angles)
        return relaxed_sc_dict, final_angles, best_energy

    def compute_clashes_and_geometry(self, sc_dict, env_atoms):
        """
        Computes true non-bonded steric clashes:
        - Severe: non-bonded distance < 1.80 A
        - Mild: non-bonded distance < 0.75 * (r_i + r_j)
        - Min heavy atom distance
        """
        if not sc_dict or len(env_atoms) == 0:
            return 0, 0, 99.0

        sc_coords = np.array([a['coord'] for a in sc_dict.values()])
        sc_radii = np.array([a['vdw'] for a in sc_dict.values()])

        env_coords = np.array([a['coord'] for a in env_atoms])
        env_radii = np.array([a['vdw'] for a in env_atoms])

        diff = sc_coords[:, np.newaxis, :] - env_coords[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        sum_radii = sc_radii[:, np.newaxis] + env_radii[np.newaxis, :]

        severe_count = int(np.sum(dists < 1.80))
        mild_count = int(np.sum(dists < (0.75 * sum_radii)))
        min_dist = float(np.min(dists)) if dists.size > 0 else 99.0

        return severe_count, mild_count, min_dist

    def compute_interface_metrics(self, residue_atoms, env_atoms):
        """
        Computes protein-DNA interface contacts (dist <= 4.5 A) and H-bonds (dist <= 3.5 A).
        """
        dna_atoms = [a for a in env_atoms if a['is_dna']]
        if not residue_atoms or not dna_atoms:
            return 0, 0

        res_coords = np.array([a['coord'] for a in residue_atoms])
        dna_coords = np.array([a['coord'] for a in dna_atoms])

        diff = res_coords[:, np.newaxis, :] - dna_coords[np.newaxis, :, :]
        dists = np.linalg.norm(diff, axis=-1)

        contacts = int(np.sum(dists <= 4.5))

        # H-bonds between N/O pairs <= 3.5 A
        hbond_count = 0
        for i, r_atom in enumerate(residue_atoms):
            if r_atom['element'] in ['N', 'O']:
                for j, d_atom in enumerate(dna_atoms):
                    if d_atom['element'] in ['N', 'O'] and dists[i, j] <= 3.5:
                        hbond_count += 1

        return contacts, hbond_count

    def compute_local_sasa(self, residue_atoms, env_atoms):
        """
        Computes local SASA approximation for target residue.
        """
        # Surface exposure approximation: Shrake-Rupley / sphere probe count
        # or FreeSASA on local cluster
        # Using analytical sphere sampling for high speed and robustness
        n_points = 64
        # Fibonacci sphere
        indices = np.arange(0, n_points, dtype=float) + 0.5
        phi = np.arccos(1 - 2 * indices / n_points)
        theta = np.pi * (1 + 5**0.5) * indices
        sphere_pts = np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=-1)

        probe_r = 1.4
        env_coords = np.array([a['coord'] for a in env_atoms])
        env_radii = np.array([a['vdw'] for a in env_atoms])

        total_sasa = 0.0
        for r_atom in residue_atoms:
            r = r_atom['vdw'] + probe_r
            pts = r_atom['coord'] + r * sphere_pts  # [n_points, 3]

            # Check occlusion by surrounding atoms
            diff = pts[:, np.newaxis, :] - env_coords[np.newaxis, :, :]  # [n_pts, n_env, 3]
            dists_sq = np.sum(diff**2, axis=-1)  # [n_pts, n_env]
            occluded = np.any(dists_sq < (env_radii[np.newaxis, :] + probe_r)**2, axis=-1)

            accessible_fraction = 1.0 - (np.sum(occluded) / n_points)
            area = 4.0 * math.pi * (r**2) * accessible_fraction
            total_sasa += area

        return round(float(total_sasa), 2)

    def write_pdb_atoms(self, out_path, fixed_env_atoms, target_bb_atoms, target_sc_atoms, res_seq, res_name, chain_id):
        """
        Writes valid PDB format file containing the local complex.
        """
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            atom_num = 1
            # Write environment atoms
            for a in fixed_env_atoms:
                c = a['coord']
                f.write(f"ATOM  {atom_num:5d} {a['name']:<4s} {a['resname']:>3s} {a['chain']:1s}{a['resseq']:4d}    "
                        f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00 20.00          {a['element']:>2s}\n")
                atom_num += 1

            # Write target backbone atoms
            for a in target_bb_atoms:
                c = a['coord']
                f.write(f"ATOM  {atom_num:5d} {a['name']:<4s} {res_name:>3s} {chain_id:1s}{int(res_seq):4d}    "
                        f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00 20.00          {a['element']:>2s}\n")
                atom_num += 1

            # Write target sidechain atoms
            for a in target_sc_atoms:
                c = a['coord']
                f.write(f"ATOM  {atom_num:5d} {a['name']:<4s} {res_name:>3s} {chain_id:1s}{int(res_seq):4d}    "
                        f"{c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00 20.00          {a['element']:>2s}\n")
                atom_num += 1
            f.write("END\n")

    def process_mutation(self, row, pdb_dir, out_wt_dir, out_raw_dir, out_rel_dir):
        """
        Processes a single mutation through complete verification, modeling, relaxation, and QC.
        """
        eid = row['Entry_ID']
        pdb_id = row['PDB'].lower()
        chain = row['PDB_Chain']
        res_seq = row['PDB_Residue_Number']
        pdb_wt = row['PDB_WT']
        wt_aa = row['Dataset_WT']
        mut_aa = row['Dataset_Mutant']
        state = row.get('Structure_State', 'WT_CRYSTAL')

        pdb_file = os.path.join(pdb_dir, f"{pdb_id}.pdb")
        if not os.path.exists(pdb_file):
            return {'Entry_ID': eid, 'Status': 'FAILED_MISSING_PDB'}

        # 1. Verification against crystal structure
        structure, target_res, status = self.load_and_verify(pdb_file, chain, res_seq, pdb_wt)
        if structure is None:
            return {'Entry_ID': eid, 'Status': status}

        # 2. Extract Neighborhood
        ca_coord, all_atoms, env_atoms = self.extract_neighborhood(structure, target_res, radius=18.0)
        fixed_env = [a for a in all_atoms if not a['is_target']]

        # 3. Model WT and Mutant states
        if state == 'WT_CRYSTAL_REVERSE_PAIR':
            # In reverse pairs, crystal has Dataset_Mutant (PDB_WT)
            # Sample WT is Dataset_WT (e.g. Ala), modeled onto backbone
            wt_3 = AA_1_TO_3.get(wt_aa.upper(), 'ALA')
            wt_bb, wt_sc_atoms, _ = self.build_initial_mutant_sidechain(target_res, wt_aa)
            wt_target_atoms = wt_bb + wt_sc_atoms

            # Sample Mutant is Dataset_Mutant (crystal's native residue PDB_WT)
            mut_3 = AA_1_TO_3.get(mut_aa.upper(), 'ALA')
            bb_atoms, raw_sc_atoms, raw_sc_dict = self.build_initial_mutant_sidechain(target_res, mut_aa)

            # Relax mutant sidechain
            rel_sc_dict, final_angles, final_e = self.relax_sidechain(mut_3, ca_coord, raw_sc_dict, env_atoms)
            rel_sc_atoms = list(rel_sc_dict.values())
        else:
            # Forward mutation: crystal is Dataset_WT
            wt_3 = target_res.get_resname().strip().upper()
            wt_target_atoms = [a for a in all_atoms if a['is_target']]

            # Model Raw Mutant
            mut_3 = AA_1_TO_3.get(mut_aa.upper(), 'ALA')
            bb_atoms, raw_sc_atoms, raw_sc_dict = self.build_initial_mutant_sidechain(target_res, mut_aa)

            # Relax Mutant
            rel_sc_dict, final_angles, final_e = self.relax_sidechain(mut_3, ca_coord, raw_sc_dict, env_atoms)
            rel_sc_atoms = list(rel_sc_dict.values())

        # Metrics for WT
        wt_contacts, wt_hbonds = self.compute_interface_metrics(wt_target_atoms, env_atoms)
        wt_sasa = self.compute_local_sasa(wt_target_atoms, env_atoms)

        # Raw mutant metrics
        raw_severe, raw_mild, raw_min_dist = self.compute_clashes_and_geometry(raw_sc_dict, env_atoms)
        raw_target_atoms = bb_atoms + raw_sc_atoms

        # Relaxed mutant metrics
        rel_severe, rel_mild, rel_min_dist = self.compute_clashes_and_geometry(rel_sc_dict, env_atoms)
        rel_target_atoms = bb_atoms + rel_sc_atoms
        rel_contacts, rel_hbonds = self.compute_interface_metrics(rel_target_atoms, env_atoms)
        rel_sasa = self.compute_local_sasa(rel_target_atoms, env_atoms)

        # Local sidechain RMSD between raw and relaxed
        if raw_sc_atoms and rel_sc_atoms and len(raw_sc_atoms) == len(rel_sc_atoms):
            raw_pts = np.array([a['coord'] for a in raw_sc_atoms])
            rel_pts = np.array([a['coord'] for a in rel_sc_atoms])
            sc_rmsd = float(np.sqrt(np.mean(np.sum((raw_pts - rel_pts)**2, axis=-1))))
        else:
            sc_rmsd = 0.0

        # Physical deltas
        env_coords = np.array([a['coord'] for a in env_atoms])
        env_radii = np.array([a['vdw'] for a in env_atoms])
        env_charges = np.array([a['charge'] for a in env_atoms])

        raw_vdw, raw_elec, _ = self.evaluate_energy(raw_sc_dict, env_coords, env_radii, env_charges)
        rel_vdw, rel_elec, _ = self.evaluate_energy(rel_sc_dict, env_coords, env_radii, env_charges)

        delta_contacts = rel_contacts - wt_contacts
        delta_hbonds = rel_hbonds - wt_hbonds
        delta_sasa = round(rel_sasa - wt_sasa, 2)
        delta_vdw = round(rel_vdw - raw_vdw, 3)
        delta_elec = round(rel_elec - raw_elec, 3)

        # 5. Save PDB structures
        wt_pdb_path = os.path.join(out_wt_dir, f"{eid}_wt.pdb")
        raw_pdb_path = os.path.join(out_raw_dir, f"{eid}_raw_mut.pdb")
        rel_pdb_path = os.path.join(out_rel_dir, f"{eid}_relaxed_mut.pdb")

        wt_bb_out = [a for a in wt_target_atoms if a['name'] in ['N', 'CA', 'C', 'O']]
        wt_sc_out = [a for a in wt_target_atoms if a['name'] not in ['N', 'CA', 'C', 'O']]

        self.write_pdb_atoms(wt_pdb_path, fixed_env, wt_bb_out, wt_sc_out, res_seq, wt_3, chain)
        self.write_pdb_atoms(raw_pdb_path, fixed_env, bb_atoms, raw_sc_atoms, res_seq, mut_3, chain)
        self.write_pdb_atoms(rel_pdb_path, fixed_env, bb_atoms, rel_sc_atoms, res_seq, mut_3, chain)

        quality_flag = 'PASS' if rel_severe == 0 else ('RESOLVED' if rel_severe < raw_severe else 'FLAG_CLASH')

        return {
            'Entry_ID': eid,
            'PDB': row['PDB'],
            'Mutation': f"{chain}:{wt_aa}{res_seq}{mut_aa}",
            'Chain': chain,
            'Residue_Number': res_seq,
            'WT_AA': wt_aa,
            'Mut_AA': mut_aa,
            'Status': 'SUCCESS',
            'Raw_Severe_Clashes': raw_severe,
            'Raw_Mild_Clashes': raw_mild,
            'Raw_Min_Distance_A': round(raw_min_dist, 3),
            'Relaxed_Severe_Clashes': rel_severe,
            'Relaxed_Mild_Clashes': rel_mild,
            'Relaxed_Min_Distance_A': round(rel_min_dist, 3),
            'Sidechain_RMSD_A': round(sc_rmsd, 3),
            'WT_Interface_Contacts': wt_contacts,
            'Relaxed_Interface_Contacts': rel_contacts,
            'Delta_Interface_Contacts': delta_contacts,
            'WT_HBonds': wt_hbonds,
            'Relaxed_HBonds': rel_hbonds,
            'Delta_HBonds': delta_hbonds,
            'WT_SASA_A2': wt_sasa,
            'Relaxed_SASA_A2': rel_sasa,
            'Delta_SASA_A2': delta_sasa,
            'Delta_vdW_Energy_kcal_mol': delta_vdw,
            'Delta_Elec_Energy_kcal_mol': delta_elec,
            'Quality_Flag': quality_flag
        }
