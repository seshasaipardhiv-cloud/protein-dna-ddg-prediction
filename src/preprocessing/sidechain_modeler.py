"""
Side-chain modeling engine for mutation-aware structural representations.
Replaces wild-type side-chains with candidate mutant rotamers,
performs local steric clash relaxation against surrounding protein and DNA atoms,
and preserves the experimental backbone and structural environment.
"""

import math
import numpy as np
import Bio.PDB as bpdb
from Bio.PDB import PDBParser, is_aa

AA_1_TO_3 = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL'
}
AA_3_TO_1 = {v: k for k, v in AA_1_TO_3.items()}

DNA_RESIDUES = {'DA', 'DC', 'DG', 'DT', 'A', 'C', 'G', 'T', 'ADE', 'CYT', 'GUA', 'THY'}

# Standard Bondi van der Waals radii
VDW_RADII = {
    'C': 1.70, 'N': 1.55, 'O': 1.52, 'P': 1.80, 'S': 1.80, 'H': 1.20
}

# Ideal side-chain templates in local backbone coordinate frame (N, CA, C at standard positions)
# CA is at origin (0, 0, 0), C is along +x axis (1.52, 0, 0), N in xy-plane with positive y
IDEAL_SIDECHAINS = {
    'ALA': [('CB', 'C', np.array([0.536, -0.771, 1.205]))],
    'GLY': [],
    'VAL': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG1', 'C', np.array([0.485, -2.285, 1.011])),
        ('CG2', 'C', np.array([1.986, -0.320, 1.399]))
    ],
    'LEU': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD1', 'C', np.array([0.540, -2.875, 2.417])),
        ('CD2', 'C', np.array([1.644, -2.842, 0.179]))
    ],
    'ILE': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG1', 'C', np.array([0.485, -2.285, 1.011])),
        ('CG2', 'C', np.array([1.986, -0.320, 1.399])),
        ('CD1', 'C', np.array([0.540, -2.875, 2.417]))
    ],
    'PRO': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.007, -1.979, 0.447])),
        ('CD', 'C', np.array([-0.655, -1.337, -0.770]))
    ],
    'PHE': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD1', 'C', np.array([1.644, -2.980, 0.685])),
        ('CD2', 'C', np.array([-0.674, -3.003, 1.139])),
        ('CE1', 'C', np.array([1.644, -4.354, 0.490])),
        ('CE2', 'C', np.array([-0.674, -4.377, 0.943])),
        ('CZ', 'C', np.array([0.485, -5.053, 0.619]))
    ],
    'TYR': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD1', 'C', np.array([1.644, -2.980, 0.685])),
        ('CD2', 'C', np.array([-0.674, -3.003, 1.139])),
        ('CE1', 'C', np.array([1.644, -4.354, 0.490])),
        ('CE2', 'C', np.array([-0.674, -4.377, 0.943])),
        ('CZ', 'C', np.array([0.485, -5.053, 0.619])),
        ('OH', 'O', np.array([0.485, -6.417, 0.426]))
    ],
    'TRP': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD1', 'C', np.array([1.479, -3.090, 0.536])),
        ('CD2', 'C', np.array([-0.669, -3.080, 1.282])),
        ('NE1', 'N', np.array([0.985, -4.341, 0.495])),
        ('CE2', 'C', np.array([-0.339, -4.363, 0.957])),
        ('CE3', 'C', np.array([-1.996, -2.839, 1.684])),
        ('CZ2', 'C', np.array([-1.278, -5.390, 1.026])),
        ('CZ3', 'C', np.array([-2.925, -3.856, 1.751])),
        ('CH2', 'C', np.array([-2.565, -5.127, 1.423]))
    ],
    'SER': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('OG', 'O', np.array([0.587, -2.138, 0.793]))
    ],
    'THR': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('OG1', 'O', np.array([0.587, -2.138, 0.793])),
        ('CG2', 'C', np.array([1.986, -0.320, 1.399]))
    ],
    'CYS': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('SG', 'S', np.array([0.441, -2.441, 0.495]))
    ],
    'MET': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('SD', 'S', np.array([0.485, -2.875, -0.707])),
        ('CE', 'C', np.array([1.986, -2.128, -1.365]))
    ],
    'ASN': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('OD1', 'O', np.array([1.517, -2.937, 1.218])),
        ('ND2', 'N', np.array([-0.655, -2.825, 0.609]))
    ],
    'GLN': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD', 'C', np.array([0.485, -3.799, 0.817])),
        ('OE1', 'O', np.array([1.517, -4.451, 1.024])),
        ('NE2', 'N', np.array([-0.655, -4.339, 0.415]))
    ],
    'ASP': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('OD1', 'O', np.array([1.517, -2.937, 1.218])),
        ('OD2', 'O', np.array([-0.655, -2.825, 0.609]))
    ],
    'GLU': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD', 'C', np.array([0.485, -3.799, 0.817])),
        ('OE1', 'O', np.array([1.517, -4.451, 1.024])),
        ('OE2', 'O', np.array([-0.655, -4.339, 0.415]))
    ],
    'HIS': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('ND1', 'N', np.array([1.597, -3.078, 0.826])),
        ('CD2', 'C', np.array([-0.573, -3.109, 1.200])),
        ('CE1', 'C', np.array([1.232, -4.341, 0.898])),
        ('NE2', 'N', np.array([-0.096, -4.385, 1.127]))
    ],
    'LYS': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD', 'C', np.array([0.485, -3.075, 2.317])),
        ('CE', 'C', np.array([0.485, -4.589, 2.123])),
        ('NZ', 'N', np.array([0.485, -5.379, 3.429]))
    ],
    'ARG': [
        ('CB', 'C', np.array([0.536, -0.771, 1.205])),
        ('CG', 'C', np.array([0.485, -2.285, 1.011])),
        ('CD', 'C', np.array([0.485, -3.075, 2.317])),
        ('NE', 'N', np.array([0.485, -4.525, 2.163])),
        ('CZ', 'C', np.array([0.485, -5.367, 3.197])),
        ('NH1', 'N', np.array([0.485, -4.922, 4.453])),
        ('NH2', 'N', np.array([0.485, -6.680, 2.973]))
    ]
}

def is_dna(residue):
    resname = residue.get_resname().strip().upper()
    return resname in DNA_RESIDUES or resname.startswith('D')

def get_backbone_frame(n_coord, ca_coord, c_coord):
    """
    Computes local orthonormal coordinate frame centered at CA.
    x-axis: CA -> C unit vector
    y-axis: in N-CA-C plane, pointing towards N
    z-axis: x x y
    """
    v1 = c_coord - ca_coord
    norm_v1 = np.linalg.norm(v1)
    if norm_v1 < 1e-6:
        return None
    e1 = v1 / norm_v1

    v2_raw = n_coord - ca_coord
    v2 = v2_raw - np.dot(v2_raw, e1) * e1
    norm_v2 = np.linalg.norm(v2)
    if norm_v2 < 1e-6:
        return None
    e2 = v2 / norm_v2

    e3 = np.cross(e1, e2)
    norm_e3 = np.linalg.norm(e3)
    if norm_e3 < 1e-6:
        return None
    e3 = e3 / norm_e3

    # R maps local ideal frame to experimental frame: x_exp = ca + R @ x_ideal
    R = np.column_stack([e1, e2, e3])
    return R

def rotate_around_axis(coords, axis, angle_rad):
    """Rotates coordinate array around an axis passing through origin by angle_rad."""
    axis = axis / np.linalg.norm(axis)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    cross_mat = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    R_axis = cos_a * np.eye(3) + sin_a * cross_mat + (1 - cos_a) * np.outer(axis, axis)
    return coords @ R_axis.T

class SidechainModeler:
    def __init__(self):
        self.parser = PDBParser(QUIET=True)

    def extract_complex_atoms(self, structure, target_chain, target_res_num, radius=18.0):
        """
        Extracts atoms around target residue CA.
        Returns:
            ca_coord: np.array (3,)
            target_residue: Bio.PDB.Residue
            all_atoms: list of dicts {'element', 'coord', 'is_dna', 'name', 'chain', 'resseq'}
        """
        target_res = None
        for model in structure:
            if target_chain in model and target_res_num in model[target_chain]:
                target_res = model[target_chain][target_res_num]
                break
        if target_res is None:
            return None, None, []

        if 'CA' not in target_res:
            return None, None, []

        ca_coord = target_res['CA'].get_coord()
        all_atoms = []

        for model in structure:
            for chain in model:
                c_id = chain.id
                for res in chain:
                    res_seq = res.id[1]
                    dna_flag = is_dna(res)
                    for atom in res.get_atoms():
                        if atom.element == 'H':
                            continue
                        coord = atom.get_coord()
                        dist = np.linalg.norm(coord - ca_coord)
                        if dist <= radius:
                            elem = atom.element.upper() if atom.element else atom.get_name()[0].upper()
                            all_atoms.append({
                                'element': elem,
                                'coord': coord,
                                'is_dna': dna_flag,
                                'name': atom.get_name().strip(),
                                'chain': c_id,
                                'resseq': res_seq
                            })
        return ca_coord, target_res, all_atoms

    def model_mutant(self, target_res, mutant_1letter, surrounding_atoms, ca_coord):
        """
        Builds mutant residue atoms, preserving backbone and scoring candidate rotamers
        to minimize steric overlap with surrounding protein and DNA atoms.
        """
        mutant_3 = AA_1_TO_3.get(mutant_1letter.upper(), 'ALA')
        
        # Required backbone atoms
        if 'N' not in target_res or 'CA' not in target_res or 'C' not in target_res or 'O' not in target_res:
            return None, "Missing backbone atoms in target residue"

        n_coord = target_res['N'].get_coord()
        ca_coord = target_res['CA'].get_coord()
        c_coord = target_res['C'].get_coord()
        o_coord = target_res['O'].get_coord()

        # Fixed backbone atoms in mutant
        mutant_atoms = [
            {'name': 'N', 'element': 'N', 'coord': n_coord},
            {'name': 'CA', 'element': 'C', 'coord': ca_coord},
            {'name': 'C', 'element': 'C', 'coord': c_coord},
            {'name': 'O', 'element': 'O', 'coord': o_coord}
        ]

        if mutant_3 == 'GLY':
            return mutant_atoms, "SUCCESS"

        ideal_atoms = IDEAL_SIDECHAINS.get(mutant_3, [])
        if not ideal_atoms:
            return mutant_atoms, "SUCCESS"

        # Construct local frame
        R = get_backbone_frame(n_coord, ca_coord, c_coord)
        if R is None:
            return None, "Failed to compute backbone orientation frame"

        # Transform ideal side chain to experimental frame
        base_sidechain = []
        for name, elem, ideal_pt in ideal_atoms:
            exp_pt = ca_coord + R @ ideal_pt
            base_sidechain.append({'name': name, 'element': elem, 'coord': exp_pt})

        if mutant_3 == 'ALA' or len(ideal_atoms) == 1:
            mutant_atoms.extend(base_sidechain)
            return mutant_atoms, "SUCCESS"

        # Candidate rotamers via chi1 rotation around CA-CB axis
        cb_atom = [a for a in base_sidechain if a['name'] == 'CB'][0]
        axis = cb_atom['coord'] - ca_coord
        rotamer_angles = [0.0, math.radians(60), math.radians(120), math.radians(180), math.radians(240), math.radians(300)]

        # Collect neighbor atoms (excluding mutated residue atoms)
        surrounding_coords = []
        surrounding_radii = []
        target_chain = target_res.get_parent().id
        target_seq = target_res.id[1]

        for a in surrounding_atoms:
            if a['chain'] == target_chain and a['resseq'] == target_seq:
                continue
            surrounding_coords.append(a['coord'])
            surrounding_radii.append(VDW_RADII.get(a['element'], 1.70))

        surrounding_coords = np.array(surrounding_coords) if surrounding_coords else None
        surrounding_radii = np.array(surrounding_radii) if surrounding_radii else None

        best_score = float('inf')
        best_sidechain = base_sidechain

        for angle in rotamer_angles:
            cand_sidechain = []
            cand_score = 0.0
            for a in base_sidechain:
                if a['name'] == 'CB':
                    c_pt = a['coord']
                else:
                    rel_pt = a['coord'] - cb_atom['coord']
                    rot_pt = rotate_around_axis(rel_pt, axis, angle)
                    c_pt = cb_atom['coord'] + rot_pt
                
                cand_sidechain.append({'name': a['name'], 'element': a['element'], 'coord': c_pt})

                if surrounding_coords is not None and len(surrounding_coords) > 0:
                    r_i = VDW_RADII.get(a['element'], 1.70)
                    dists = np.linalg.norm(surrounding_coords - c_pt, axis=1)
                    overlaps = (r_i + surrounding_radii) - dists
                    clashes = np.maximum(0.0, overlaps)
                    cand_score += np.sum(clashes ** 2)

            if cand_score < best_score:
                best_score = cand_score
                best_sidechain = cand_sidechain

        mutant_atoms.extend(best_sidechain)
        return mutant_atoms, "SUCCESS"
