"""
Stage 29: Patch Signature & Geometric Tokenization
===================================================
Constructs structured numerical descriptors for:
    1. Protein patch signature (chemistry, composition, topology)
    2. DNA patch signature (base identity, groove, shape parameters)
    3. Cross-partner signature (contact map, interface distances, angles)
    4. Mutation chemistry delta (WT -> MUT biophysical property shifts)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .patch_extractor import InteractionPatch

# Standard physicochemical scales for 20 amino acids
# [charge, volume, hydropathy, polarity, hb_donors, hb_acceptors, aromaticity]
AA_PHYSICOCHEMISTRY = {
    'ALA': np.array([0.0, 88.6, 1.8, 0.0, 1.0, 1.0, 0.0]),
    'ARG': np.array([1.0, 173.4, -4.5, 1.0, 5.0, 1.0, 0.0]),
    'ASN': np.array([0.0, 114.1, -3.5, 1.0, 2.0, 2.0, 0.0]),
    'ASP': np.array([-1.0, 111.1, -3.5, 1.0, 1.0, 3.0, 0.0]),
    'CYS': np.array([0.0, 108.5, 2.5, 0.0, 1.0, 1.0, 0.0]),
    'GLN': np.array([0.0, 143.8, -3.5, 1.0, 2.0, 2.0, 0.0]),
    'GLU': np.array([-1.0, 138.4, -3.5, 1.0, 1.0, 3.0, 0.0]),
    'GLY': np.array([0.0, 60.1, -0.4, 0.0, 1.0, 1.0, 0.0]),
    'HIS': np.array([0.5, 153.2, -3.2, 1.0, 2.0, 2.0, 1.0]),
    'ILE': np.array([0.0, 166.7, 4.5, 0.0, 1.0, 1.0, 0.0]),
    'LEU': np.array([0.0, 166.7, 3.8, 0.0, 1.0, 1.0, 0.0]),
    'LYS': np.array([1.0, 168.6, -3.9, 1.0, 3.0, 1.0, 0.0]),
    'MET': np.array([0.0, 162.9, 1.9, 0.0, 1.0, 1.0, 0.0]),
    'PHE': np.array([0.0, 189.9, 2.8, 0.0, 1.0, 1.0, 1.0]),
    'PRO': np.array([0.0, 112.7, -1.6, 0.0, 0.0, 1.0, 0.0]),
    'SER': np.array([0.0, 89.0, -0.8, 1.0, 2.0, 2.0, 0.0]),
    'THR': np.array([0.0, 116.1, -0.7, 1.0, 2.0, 2.0, 0.0]),
    'TRP': np.array([0.0, 227.8, -0.9, 0.5, 2.0, 1.0, 1.0]),
    'TYR': np.array([0.0, 193.6, -1.3, 1.0, 2.0, 2.0, 1.0]),
    'VAL': np.array([0.0, 140.0, 4.2, 0.0, 1.0, 1.0, 0.0]),
}

# 1-letter to 3-letter mapping
ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'DA': 'DA', 'DC': 'DC', 'DG': 'DG', 'DT': 'DT',
}

# DNA Base physical properties:
# [is_purine, is_pyrimidine, major_donors, major_acceptors, minor_donors, minor_acceptors, wc_hbonds, stacking_energy]
DNA_BASE_PROPERTIES = {
    'DA': np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, -6.5]),
    'A':  np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 2.0, -6.5]),
    'DC': np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 3.0, -8.2]),
    'C':  np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 3.0, -8.2]),
    'DG': np.array([1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 3.0, -8.2]),
    'G':  np.array([1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 3.0, -8.2]),
    'DT': np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, -6.5]),
    'T':  np.array([0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, -6.5]),
}


def normalize_entity(ent: str) -> str:
    s = ent.strip().upper()
    return ONE_TO_THREE.get(s, s)


def get_aa_physicochemistry(resname: str) -> np.ndarray:
    norm = normalize_entity(resname)
    return AA_PHYSICOCHEMISTRY.get(norm, np.zeros(7, dtype=np.float64))


def get_dna_properties(base_name: str) -> np.ndarray:
    b = base_name.strip().upper()
    if b in DNA_BASE_PROPERTIES:
        return DNA_BASE_PROPERTIES[b]
    if b.startswith('D') and b[1:] in DNA_BASE_PROPERTIES:
        return DNA_BASE_PROPERTIES[b[1:]]
    return np.zeros(8, dtype=np.float64)


@dataclass
class PatchSignature:
    protein_vec: np.ndarray        # (16,)
    dna_vec: np.ndarray            # (16,)
    cross_partner_vec: np.ndarray  # (16,)
    mutation_delta_vec: np.ndarray # (12,)
    combined_token: np.ndarray     # (60,)
    radius: float
    pdb_id: str
    mutation_key: str


def build_protein_patch_signature(patch: InteractionPatch, row: Dict) -> np.ndarray:
    """
    Encodes protein branch signature:
    - WT AA chemistry (7)
    - Patch residue composition summary (charge, aromaticity, hydropathy) (5)
    - Protein atom count / local packing density (4)
    Total: 16 dims.
    """
    wt_phys = get_aa_physicochemistry(patch.wt_entity)  # 7

    # Neighborhood chemistry
    if len(patch.protein_residues) > 0:
        neigh_phys = np.mean([get_aa_physicochemistry(r[2]) for r in patch.protein_residues], axis=0)
    else:
        neigh_phys = wt_phys

    comp_summary = np.array([
        neigh_phys[0],  # avg charge
        neigh_phys[1] / 200.0,  # normalized volume
        neigh_phys[2] / 5.0,  # normalized hydropathy
        neigh_phys[4] + neigh_phys[5],  # total H-bond capacity
        neigh_phys[6],  # aromatic fraction
    ])  # 5

    # Density & structural metrics
    topo_dist = float(row.get('topo_dist_to_interface_A', patch.min_prot_dna_dist))
    packing = float(row.get('wt_packing_density', patch.interface_density))
    b_factor = float(row.get('topo_b_factor_zscore', 0.0))
    vol = len(patch.protein_atoms) / 100.0

    struct_summary = np.array([topo_dist / 10.0, packing, b_factor, vol])  # 4

    vec = np.concatenate([wt_phys, comp_summary, struct_summary])
    return vec[:16]


def build_dna_patch_signature(patch: InteractionPatch, row: Dict) -> np.ndarray:
    """
    Encodes DNA branch signature:
    - Contacted base properties / mutated base properties (8)
    - Local shape proxies (minor groove, roll, twist, flexibility) (8)
    Total: 16 dims.
    """
    if patch.is_dna_mutation:
        base_prop = get_dna_properties(patch.wt_entity)
    elif len(patch.dna_nucleotides) > 0:
        base_prop = np.mean([get_dna_properties(n[2]) for n in patch.dna_nucleotides], axis=0)
    else:
        # Fallback from row or default B-DNA
        base_prop = np.array([0.5, 0.5, 1.0, 1.0, 0.5, 1.0, 2.5, -7.0])  # 8

    # Shape and groove features
    wc_hbonds = float(row.get('bio_dna_delta_wc_hbonds', base_prop[6]))
    major_groove = float(row.get('bio_dna_major_groove_don_acc_change', 0.0))
    minor_groove = float(row.get('bio_dna_minor_groove_don_acc_change', 0.0))
    dna_rmsd = float(row.get('dna_backbone_rmsd', 0.5))
    prot_dna_hb = float(row.get('wt_prot_dna_hbonds', 1.0))
    salt_br = float(row.get('wt_salt_bridges', 0.0))
    coulomb = float(row.get('wt_coulomb', -5.0)) / 20.0
    stacking = float(row.get('wt_stacking', base_prop[7])) / 10.0

    shape_summary = np.array([
        wc_hbonds / 3.0, major_groove, minor_groove, dna_rmsd,
        prot_dna_hb / 5.0, salt_br / 3.0, coulomb, stacking,
    ])  # 8

    vec = np.concatenate([base_prop, shape_summary])
    return vec[:16]


def build_cross_partner_signature(patch: InteractionPatch, row: Dict) -> np.ndarray:
    """
    Encodes cross-partner interaction topology:
    - Canonical coordinate distribution (mean, std in u1, u2, u3) (6)
    - Contact counts & density (5)
    - Interaction energetics (van der Waals, electrostatics, solvation) (5)
    Total: 16 dims.
    """
    if len(patch.atoms) > 0:
        locs = np.array([a.local_coord for a in patch.atoms])
        mean_loc = np.mean(locs, axis=0)
        std_loc = np.std(locs, axis=0)
    else:
        mean_loc = np.zeros(3)
        std_loc = np.ones(3)

    coord_stats = np.concatenate([mean_loc, std_loc])  # 6

    # Contact numbers
    contacts_5A = patch.n_prot_dna_contacts_5A
    min_dist = patch.min_prot_dna_dist
    p_count = patch.n_prot_atoms
    d_count = patch.n_dna_atoms
    density = patch.interface_density

    topo_stats = np.array([
        contacts_5A / 10.0,
        min_dist / 10.0,
        p_count / 50.0,
        d_count / 50.0,
        density,
    ])  # 5

    # Energy terms
    e_elec = float(row.get('E_elec_WT_kcal', -10.0)) / 50.0
    e_vdw = float(row.get('E_vdw_WT_kcal', -15.0)) / 50.0
    e_solv = float(row.get('E_solv_WT_kcal', 5.0)) / 50.0
    e_hbond = float(row.get('E_hbond_WT_kcal', -5.0)) / 20.0
    tot_mm = float(row.get('Total_MM_Energy_Delta_kcal', 0.0)) / 30.0

    energies = np.array([e_elec, e_vdw, e_solv, e_hbond, tot_mm])  # 5

    vec = np.concatenate([coord_stats, topo_stats, energies])
    return vec[:16]


def build_mutation_chemistry_delta(patch: InteractionPatch, row: Dict) -> np.ndarray:
    """
    Encodes the mutation perturbation delta:
    WT properties -> MUT properties
    Total: 12 dims.
    """
    if patch.is_dna_mutation:
        p_wt = get_dna_properties(patch.wt_entity)
        p_mut = get_dna_properties(patch.mut_entity)
        delta_p = p_mut - p_wt  # 8 dims
        is_transversion = float(row.get('bio_dna_is_transversion', 0.0))
        is_transition = float(row.get('bio_dna_is_transition', 0.0))
        extra = np.array([is_transversion, is_transition, delta_p[6], delta_p[7]])
        return np.concatenate([delta_p[:8], extra])[:12]
    else:
        p_wt = get_aa_physicochemistry(patch.wt_entity)
        p_mut = get_aa_physicochemistry(patch.mut_entity)
        delta_p = p_mut - p_wt  # 7 dims: [d_charge, d_vol, d_hydro, d_pol, d_don, d_acc, d_arom]

        d_charge = delta_p[0]
        d_vol = delta_p[1] / 100.0
        d_hydro = delta_p[2] / 5.0
        d_pol = delta_p[3]
        d_don = delta_p[4] / 3.0
        d_acc = delta_p[5] / 3.0
        d_arom = delta_p[6]

        is_charge_flip = float(row.get('bio_is_charge_flip', 1.0 if abs(d_charge) >= 2.0 else 0.0))
        is_pro = float(row.get('bio_is_proline_mutation', 1.0 if patch.mut_entity == 'PRO' else 0.0))
        is_gly = float(row.get('bio_is_glycine_mutation', 1.0 if patch.mut_entity == 'GLY' else 0.0))
        is_arom_lost = float(row.get('bio_is_aromatic_lost', 1.0 if d_arom < 0 else 0.0))
        is_arom_gain = float(row.get('bio_is_aromatic_gained', 1.0 if d_arom > 0 else 0.0))

        delta_vec = np.array([
            d_charge, d_vol, d_hydro, d_pol, d_don, d_acc, d_arom,
            is_charge_flip, is_pro, is_gly, is_arom_lost, is_arom_gain
        ])  # 12
        return delta_vec[:12]


def build_patch_signature(patch: InteractionPatch, row: Dict) -> PatchSignature:
    """
    Builds the full multi-branch signature for an interaction patch.
    Combined vector dimension: 16 + 16 + 16 + 12 = 60 dims.
    """
    p_vec = build_protein_patch_signature(patch, row)
    d_vec = build_dna_patch_signature(patch, row)
    c_vec = build_cross_partner_signature(patch, row)
    m_vec = build_mutation_chemistry_delta(patch, row)

    combined = np.concatenate([p_vec, d_vec, c_vec, m_vec], axis=0)

    return PatchSignature(
        protein_vec=p_vec,
        dna_vec=d_vec,
        cross_partner_vec=c_vec,
        mutation_delta_vec=m_vec,
        combined_token=combined,
        radius=patch.radius,
        pdb_id=patch.pdb_id,
        mutation_key=patch.mutation_key,
    )
