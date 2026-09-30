"""
Stage 30: Directional Mutation-Transformation Vector
====================================================
Constructs explicit, directional mutation-transformation representations:
    T_full = [T_chem, T_geom, T_contact, T_shape]

Key Properties:
    1. Strictly directional: T(WT -> MUT) = -T(MUT -> WT)
    2. Does NOT collapse WT and MUT into a single undirected embedding
    3. Decomposed into 4 distinct physical and geometric transformation levels:
        - T_chem (16 dims): Amino acid / nucleotide chemical property shifts
        - T_geom (12 dims): Canonical frame coordinate and interface displacement deltas
        - T_contact (12 dims): Lost, gained, and net contact/H-bond/salt-bridge deltas
        - T_shape (12 dims): DNA groove width, WC H-bonds, and helical shape deltas
        Total T_full: 52 dims.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import numpy as np

# Standard physicochemical scales [charge, volume, hydropathy, polarity, donors, acceptors, aromaticity]
AA_PHYS = {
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

ONE_TO_THREE = {
    'A': 'ALA', 'R': 'ARG', 'N': 'ASN', 'D': 'ASP', 'C': 'CYS',
    'Q': 'GLN', 'E': 'GLU', 'G': 'GLY', 'H': 'HIS', 'I': 'ILE',
    'L': 'LEU', 'K': 'LYS', 'M': 'MET', 'F': 'PHE', 'P': 'PRO',
    'S': 'SER', 'T': 'THR', 'W': 'TRP', 'Y': 'TYR', 'V': 'VAL',
    'DA': 'DA', 'DC': 'DC', 'DG': 'DG', 'DT': 'DT',
}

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


def normalize_resname(res: str) -> str:
    s = res.strip().upper()
    return ONE_TO_THREE.get(s, s)


@dataclass
class MutationTransformation:
    t_chem: np.ndarray      # (16,)
    t_geom: np.ndarray      # (12,)
    t_contact: np.ndarray   # (12,)
    t_shape: np.ndarray     # (12,)
    t_full: np.ndarray      # (52,)
    wt_entity: str
    mut_entity: str
    is_dna: bool
    mutation_class: str


def compute_chemical_transformation(wt_ent: str, mut_ent: str, row: Dict) -> np.ndarray:
    """
    Computes T_chem (16 dims):
        - Direct AA property deltas (MUT - WT): charge, vol, hydro, pol, don, acc, arom (7)
        - Mutation class indicators: charge flip, aromatic lost/gained, pro/gly, size shift (9)
    """
    wt_norm = normalize_resname(wt_ent)
    mut_norm = normalize_resname(mut_ent)
    is_dna = wt_norm in DNA_BASE_PROPERTIES or mut_norm in DNA_BASE_PROPERTIES

    if is_dna:
        p_wt = DNA_BASE_PROPERTIES.get(wt_norm, np.zeros(8, dtype=np.float64))
        p_mut = DNA_BASE_PROPERTIES.get(mut_norm, np.zeros(8, dtype=np.float64))
        delta_p = p_mut - p_wt  # 8 dims
        is_transversion = float(row.get('bio_dna_is_transversion', 0.0))
        is_transition = float(row.get('bio_dna_is_transition', 0.0))
        extra = np.zeros(8, dtype=np.float64)
        extra[0] = is_transversion
        extra[1] = is_transition
        return np.concatenate([delta_p, extra])[:16]

    p_wt = AA_PHYS.get(wt_norm, np.zeros(7, dtype=np.float64))
    p_mut = AA_PHYS.get(mut_norm, np.zeros(7, dtype=np.float64))
    delta = p_mut - p_wt  # 7 dims: [d_charge, d_vol, d_hydro, d_pol, d_don, d_acc, d_arom]

    d_charge = delta[0]
    d_vol = delta[1] / 100.0
    d_hydro = delta[2] / 5.0
    d_pol = delta[3]
    d_don = delta[4] / 3.0
    d_acc = delta[5] / 3.0
    d_arom = delta[6]

    # Explicit directional mutation indicators
    is_charge_gain = 1.0 if d_charge > 0.5 else 0.0
    is_charge_loss = 1.0 if d_charge < -0.5 else 0.0
    is_arom_gain = 1.0 if d_arom > 0.5 else 0.0
    is_arom_loss = 1.0 if d_arom < -0.5 else 0.0
    is_vol_gain = 1.0 if d_vol > 0.2 else 0.0
    is_vol_loss = 1.0 if d_vol < -0.2 else 0.0
    is_polar_gain = 1.0 if d_pol > 0.5 else 0.0
    is_polar_loss = 1.0 if d_pol < -0.5 else 0.0
    is_pro_mutation = 1.0 if (mut_norm == 'PRO' and wt_norm != 'PRO') else (-1.0 if wt_norm == 'PRO' else 0.0)

    t_chem = np.array([
        d_charge, d_vol, d_hydro, d_pol, d_don, d_acc, d_arom,
        is_charge_gain - is_charge_loss,  # directional charge
        is_arom_gain - is_arom_loss,      # directional aromaticity
        is_vol_gain - is_vol_loss,        # directional volume
        is_polar_gain - is_polar_loss,    # directional polarity
        is_pro_mutation,                  # proline effect
        d_charge * d_vol,                 # interaction
        d_hydro * d_pol,
        d_don - d_acc,                    # donor/acceptor balance
        float(row.get('delta_charge', d_charge)),
    ], dtype=np.float64)

    return t_chem[:16]


def compute_geometric_transformation(row: Dict) -> np.ndarray:
    """
    Computes T_geom (12 dims):
        - Local RMSD, interface RMSD, backbone RMSD deltas
        - Centroid displacement proxies in canonical frame
        - Interface distance deltas and packing shifts
    """
    local_rmsd = float(row.get('local_rmsd', 0.2))
    interface_rmsd = float(row.get('interface_rmsd', 0.2))
    prot_bb_rmsd = float(row.get('protein_backbone_rmsd', 0.2))
    dna_bb_rmsd = float(row.get('dna_backbone_rmsd', 0.2))

    d_packing = float(row.get('delta_packing_density', 0.0))
    d_cavity = float(row.get('delta_cavity_vol', 0.0)) / 50.0
    d_sasa = float(row.get('delta_sasa_proxy', 0.0)) / 100.0
    d_contact_order = float(row.get('delta_contact_order', 0.0))
    d_density = float(row.get('delta_interface_density', 0.0))

    # Proxy directional coordinate displacements
    dx = float(row.get('Delta_E_vdw_kcal', 0.0)) / 20.0
    dy = float(row.get('Delta_E_elec_kcal', 0.0)) / 20.0
    dz = float(row.get('Delta_E_solv_kcal', 0.0)) / 20.0

    t_geom = np.array([
        local_rmsd, interface_rmsd, prot_bb_rmsd, dna_bb_rmsd,
        d_packing, d_cavity, d_sasa, d_contact_order, d_density,
        dx, dy, dz
    ], dtype=np.float64)

    return t_geom[:12]


def compute_contact_transformation(row: Dict) -> np.ndarray:
    """
    Computes T_contact (12 dims):
        - Contacts lost, contacts gained, net contact change
        - H-bond lost/gained, salt-bridge lost/gained, stacking lost/gained
        - Electrostatic and van der Waals contact energetics
    """
    c_lost = float(row.get('contacts_lost', 0.0))
    c_gained = float(row.get('contacts_gained', 0.0))
    net_c = float(row.get('net_contact_change', c_gained - c_lost))

    hb_lost = float(row.get('hbond_lost', 0.0))
    hb_gained = float(row.get('hbond_gained', 0.0))
    net_hb = float(row.get('net_hbond_change', hb_gained - hb_lost))

    sb_lost = float(row.get('saltbridge_lost', 0.0))
    sb_gained = float(row.get('saltbridge_gained', 0.0))
    net_sb = float(row.get('net_saltbridge_change', sb_gained - sb_lost))

    stk_lost = float(row.get('stacking_lost', 0.0))
    stk_gained = float(row.get('stacking_gained', 0.0))
    net_stk = float(row.get('net_stacking_change', stk_gained - stk_lost))

    t_contact = np.array([
        c_gained - c_lost,   # net signed contact change
        net_c / 5.0,
        hb_gained - hb_lost, # net signed hbond change
        net_hb / 3.0,
        sb_gained - sb_lost, # net signed saltbridge change
        net_sb / 2.0,
        stk_gained - stk_lost, # net signed stacking change
        net_stk / 2.0,
        float(row.get('delta_prot_dna_hbonds', net_hb)),
        float(row.get('delta_salt_bridges', net_sb)),
        float(row.get('Delta_E_hbond_kcal', 0.0)) / 10.0,
        float(row.get('Total_MM_Energy_Delta_kcal', 0.0)) / 30.0,
    ], dtype=np.float64)

    return t_contact[:12]


def compute_shape_transformation(row: Dict) -> np.ndarray:
    """
    Computes T_shape (12 dims):
        - DNA major and minor groove donor/acceptor changes
        - Watson-Crick H-bond delta
        - Local DNA conformation and flexibility shifts
    """
    d_wc = float(row.get('bio_dna_delta_wc_hbonds', 0.0))
    major_groove = float(row.get('bio_dna_major_groove_don_acc_change', 0.0))
    minor_groove = float(row.get('bio_dna_minor_groove_don_acc_change', 0.0))
    dna_rmsd = float(row.get('dna_backbone_rmsd', 0.0))
    d_coulomb = float(row.get('delta_coulomb', 0.0)) / 20.0
    d_stacking = float(row.get('delta_stacking', 0.0)) / 10.0
    d_pka = float(row.get('delta_pka_shift', 0.0)) / 5.0

    t_shape = np.array([
        d_wc / 3.0, major_groove, minor_groove, dna_rmsd,
        d_coulomb, d_stacking, d_pka,
        major_groove - minor_groove,
        d_wc * major_groove,
        float(row.get('bio_dna_is_transversion', 0.0)),
        float(row.get('bio_dna_is_transition', 0.0)),
        float(row.get('topo_interface_contact_density', 0.0)),
    ], dtype=np.float64)

    return t_shape[:12]


def build_mutation_transformation(row: Dict) -> MutationTransformation:
    """
    Builds the full 52-dimensional directional mutation transformation vector.
    """
    wt_ent = str(row.get('wt_entity', 'ALA'))
    mut_ent = str(row.get('mut_entity', 'ALA'))
    is_dna = normalize_resname(wt_ent) in DNA_BASE_PROPERTIES

    t_chem = compute_chemical_transformation(wt_ent, mut_ent, row)
    t_geom = compute_geometric_transformation(row)
    t_contact = compute_contact_transformation(row)
    t_shape = compute_shape_transformation(row)

    t_full = np.concatenate([t_chem, t_geom, t_contact, t_shape], axis=0)

    # Determine qualitative mutation class
    d_charge = t_chem[0]
    d_vol = t_chem[1]
    if is_dna:
        mut_class = "DNA_MUTATION"
    elif abs(d_charge) >= 1.0:
        mut_class = "CHARGE_CHANGE"
    elif abs(d_vol) > 0.2:
        mut_class = "SIZE_CHANGE"
    elif abs(t_chem[6]) > 0.5:
        mut_class = "AROMATIC_CHANGE"
    else:
        mut_class = "POLAR_HYDROPHOBIC_CHANGE"

    return MutationTransformation(
        t_chem=t_chem,
        t_geom=t_geom,
        t_contact=t_contact,
        t_shape=t_shape,
        t_full=t_full,
        wt_entity=wt_ent,
        mut_entity=mut_ent,
        is_dna=is_dna,
        mutation_class=mut_class,
    )


def reverse_transformation(trans: MutationTransformation) -> MutationTransformation:
    """
    Computes reverse transformation MUT -> WT:
        T(MUT -> WT) = -T(WT -> MUT)
    """
    return MutationTransformation(
        t_chem=-trans.t_chem,
        t_geom=-trans.t_geom,
        t_contact=-trans.t_contact,
        t_shape=-trans.t_shape,
        t_full=-trans.t_full,
        wt_entity=trans.mut_entity,
        mut_entity=trans.wt_entity,
        is_dna=trans.is_dna,
        mutation_class=trans.mutation_class,
    )
