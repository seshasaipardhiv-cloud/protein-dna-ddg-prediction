"""
Unbound Monomer Desolvation Engine
==================================
Calculates the desolvation free energy difference:
    DeltaDelta G_unbound(WT -> MUT) = Delta G_desolv(WT) - Delta G_desolv(MUT)

Physics Motivation:
-------------------
Protein-DNA binding involves extracting residues/bases from bulk aqueous solvent
into the low-dielectric macromolecular interface. The unbound monomer state carries
an intrinsic desolvation penalty that is mutation-dependent.

Features & Scales:
------------------
1. Kyte-Doolittle Hydropathy Index
2. Wimley-White Whole-Residue Octanol/Water Transfer Free Energy (kcal/mol)
3. Eisenberg Consensus Hydrophobicity Scale
4. Born Electrostatic Self-Energy Desolvation (q^2 / (2 * r_Born))
5. Standard Monomer Solvent Accessible Surface Area (SASA, Å^2)
6. DNA Base Hydration Free Energies (dA, dC, dG, dT)

Antisymmetry:
-------------
Guarantees exact sign reversal:
    DeltaDelta G_unbound(MUT -> WT) = - DeltaDelta G_unbound(WT -> MUT)
"""

import numpy as np
from typing import Dict, Any, List, Tuple, Optional



# Kyte-Doolittle Hydropathy Scale
KYTE_DOOLITTLE = {
    'ILE': 4.5, 'VAL': 4.2, 'LEU': 3.8, 'PHE': 2.8, 'CYS': 2.5,
    'MET': 1.9, 'ALA': 1.8, 'GLY': -0.4, 'THR': -0.7, 'SER': -0.8,
    'TRP': -0.9, 'TYR': -1.3, 'PRO': -1.6, 'HIS': -3.2, 'GLU': -3.5,
    'GLN': -3.5, 'ASP': -3.5, 'ASN': -3.5, 'LYS': -3.9, 'ARG': -4.5,
}

# Wimley-White Octanol-to-Water Transfer Free Energy (kcal/mol)
WIMLEY_WHITE = {
    'ALA': 0.50, 'ARG': -1.81, 'ASN': -0.85, 'ASP': -3.64, 'CYS': 0.02,
    'GLN': -0.77, 'GLU': -3.63, 'GLY': 1.15, 'HIS': -0.11, 'ILE': 1.12,
    'LEU': 1.25, 'LYS': -2.80, 'MET': 0.67, 'PHE': 1.71, 'PRO': 0.14,
    'SER': -0.46, 'THR': -0.25, 'TRP': 2.09, 'TYR': 0.71, 'VAL': 0.46,
}

# Eisenberg Consensus Hydrophobicity
EISENBERG = {
    'ILE': 0.73, 'PHE': 0.61, 'VAL': 0.54, 'LEU': 0.53, 'TRP': 0.37,
    'MET': 0.26, 'ALA': 0.25, 'GLY': 0.16, 'CYS': 0.04, 'TYR': 0.02,
    'PRO': -0.07, 'THR': -0.18, 'SER': -0.26, 'HIS': -0.40, 'GLU': -0.62,
    'ASN': -0.64, 'GLN': -0.69, 'ASP': -0.72, 'LYS': -1.10, 'ARG': -1.80,
}

# Formal charge at physiological pH (7.4)
FORMAL_CHARGE = {
    'ARG': 1.0, 'LYS': 1.0, 'HIS': 0.1, 'ASP': -1.0, 'GLU': -1.0,
    'ALA': 0.0, 'CYS': 0.0, 'GLN': 0.0, 'GLY': 0.0, 'ILE': 0.0,
    'LEU': 0.0, 'MET': 0.0, 'ASN': 0.0, 'PRO': 0.0, 'SER': 0.0,
    'THR': 0.0, 'VAL': 0.0, 'TRP': 0.0, 'TYR': 0.0, 'PHE': 0.0,
}

# Effective Born radius of sidechains (Å)
BORN_RADIUS = {
    'ARG': 2.8, 'LYS': 2.6, 'HIS': 2.4, 'ASP': 2.2, 'GLU': 2.4,
    'ALA': 1.8, 'CYS': 2.0, 'GLN': 2.3, 'GLY': 1.5, 'ILE': 2.4,
    'LEU': 2.4, 'MET': 2.4, 'ASN': 2.1, 'PRO': 2.1, 'SER': 1.9,
    'THR': 2.1, 'VAL': 2.2, 'TRP': 2.9, 'TYR': 2.7, 'PHE': 2.6,
}

# Standard Monomer SASA (Å^2) (Tien et al. 2013)
MONOMER_SASA = {
    'ALA': 129.0, 'ARG': 274.0, 'ASN': 195.0, 'ASP': 193.0, 'CYS': 167.0,
    'GLN': 225.0, 'GLU': 223.0, 'GLY': 104.0, 'HIS': 224.0, 'ILE': 197.0,
    'LEU': 201.0, 'LYS': 236.0, 'MET': 224.0, 'PHE': 240.0, 'PRO': 159.0,
    'SER': 155.0, 'THR': 172.0, 'TRP': 285.0, 'TYR': 263.0, 'VAL': 174.0,
}

# DNA Base Hydration Free Energies (kcal/mol) (Cabani et al.)
DNA_BASE_HYDRATION = {
    'A': -10.5, 'DA': -10.5, 'ADE': -10.5,
    'C': -15.2, 'DC': -15.2, 'CYT': -15.2,
    'G': -19.8, 'DG': -19.8, 'GUA': -19.8,
    'T': -9.8,  'DT': -9.8,  'THY': -9.8,
}


def _clean_entity(ent: str) -> str:
    e = str(ent).upper().strip()
    # Map 1-letter to 3-letter if needed
    one_to_three = {
        'A': 'ALA', 'C': 'CYS', 'D': 'ASP', 'E': 'GLU', 'F': 'PHE',
        'G': 'GLY', 'H': 'HIS', 'I': 'ILE', 'K': 'LYS', 'L': 'LEU',
        'M': 'MET', 'N': 'ASN', 'P': 'PRO', 'Q': 'GLN', 'R': 'ARG',
        'S': 'SER', 'T': 'THR', 'V': 'VAL', 'W': 'TRP', 'Y': 'TYR',
    }
    if len(e) == 1 and e in one_to_three:
        return one_to_three[e]
    return e


class UnboundDesolvationEngine:
    """
    Computes analytical and learned desolvation free energy differences for monomer states.
    Strictly preserves antisymmetry under WT <-> MUT reversal.
    """
    def __init__(
        self,
        w_kd: float = 0.08,
        w_ww: float = 0.12,
        w_eisen: float = 0.20,
        w_born: float = 0.15,
        w_sasa: float = 0.002,
        w_dna: float = 0.10,
    ):
        self.w_kd = w_kd
        self.w_ww = w_ww
        self.w_eisen = w_eisen
        self.w_born = w_born
        self.w_sasa = w_sasa
        self.w_dna = w_dna

        # Dielectric constants: bulk water eps_solv ~ 78.4, interface/protein eps_int ~ 4.0
        self.eps_water = 78.4
        self.eps_int = 4.0
        # Born electrostatic factor: 332.06 kcal*Å / (mol*e^2)
        self.born_factor = 332.06 * 0.5 * (1.0 / self.eps_int - 1.0 / self.eps_water)

    def compute_single(
        self,
        wt_entity: str,
        mut_entity: str,
        is_dna: bool = False,
    ) -> float:
        """
        Computes DeltaDelta G_unbound(WT -> MUT) in kcal/mol.
        Guarantees DeltaDelta G_unbound(MUT -> WT) = - DeltaDelta G_unbound(WT -> MUT).
        """
        wt = _clean_entity(wt_entity)
        mut = _clean_entity(mut_entity)

        if wt == mut:
            return 0.0

        if is_dna:
            # DNA nucleotide substitution
            g_wt = DNA_BASE_HYDRATION.get(wt, DNA_BASE_HYDRATION.get(wt[0], -13.0))
            g_mut = DNA_BASE_HYDRATION.get(mut, DNA_BASE_HYDRATION.get(mut[0], -13.0))
            # Desolvation difference: Delta G_desolv(WT) - Delta G_desolv(MUT) = -g_wt - (-g_mut) = g_mut - g_wt
            return float(self.w_dna * (g_mut - g_wt))

        # Protein amino acid substitution
        # 1. Hydropathy differences
        kd_wt = KYTE_DOOLITTLE.get(wt, 0.0)
        kd_mut = KYTE_DOOLITTLE.get(mut, 0.0)
        delta_kd = kd_wt - kd_mut

        # 2. Wimley-White transfer free energy
        ww_wt = WIMLEY_WHITE.get(wt, 0.0)
        ww_mut = WIMLEY_WHITE.get(mut, 0.0)
        delta_ww = ww_wt - ww_mut

        # 3. Eisenberg hydrophobicity
        eisen_wt = EISENBERG.get(wt, 0.0)
        eisen_mut = EISENBERG.get(mut, 0.0)
        delta_eisen = eisen_wt - eisen_mut

        # 4. Born self-energy desolvation
        q_wt = FORMAL_CHARGE.get(wt, 0.0)
        r_wt = BORN_RADIUS.get(wt, 2.0)
        born_wt = self.born_factor * (q_wt ** 2) / r_wt

        q_mut = FORMAL_CHARGE.get(mut, 0.0)
        r_mut = BORN_RADIUS.get(mut, 2.0)
        born_mut = self.born_factor * (q_mut ** 2) / r_mut
        delta_born = born_wt - born_mut

        # 5. SASA desolvation
        sasa_wt = MONOMER_SASA.get(wt, 180.0)
        sasa_mut = MONOMER_SASA.get(mut, 180.0)
        delta_sasa = sasa_wt - sasa_mut

        # Linear combination
        ddg_unbound = (
            self.w_kd * delta_kd +
            self.w_ww * delta_ww +
            self.w_eisen * delta_eisen +
            self.w_born * delta_born +
            self.w_sasa * delta_sasa
        )
        return float(ddg_unbound)


def compute_unbound_desolvation(
    wt_entity: str,
    mut_entity: str,
    is_dna: bool = False,
    engine: Optional[UnboundDesolvationEngine] = None,
) -> float:
    if engine is None:
        engine = UnboundDesolvationEngine()
    return engine.compute_single(wt_entity, mut_entity, is_dna=is_dna)


def compute_unbound_desolvation_batch(
    wt_entities: List[str],
    mut_entities: List[str],
    is_dna_list: List[bool],
    engine: Optional[UnboundDesolvationEngine] = None,
) -> np.ndarray:
    if engine is None:
        engine = UnboundDesolvationEngine()
    results = [
        engine.compute_single(wt, mut, is_dna=is_d)
        for wt, mut, is_d in zip(wt_entities, mut_entities, is_dna_list)
    ]
    return np.array(results, dtype=np.float32)
