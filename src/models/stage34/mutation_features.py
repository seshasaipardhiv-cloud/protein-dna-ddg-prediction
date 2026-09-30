"""
Stage 34: Mutation Features (Protein & DNA)
===========================================
Implements established physicochemical scales, substitution matrices,
and DNA mutation chemistry for PDA-MutPred and mmCSM-NA feature regimes.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


# 1. Established Amino Acid Physicochemical Properties
# Kyte-Doolittle Hydropathy
KYTE_DOOLITTLE = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2,
}

# Grantham Polarity
GRANTHAM_POLARITY = {
    'A': 8.1, 'R': 10.5, 'N': 11.6, 'D': 13.0, 'C': 5.5,
    'Q': 10.5, 'E': 12.3, 'G': 9.0, 'H': 10.4, 'I': 5.2,
    'L': 4.9, 'K': 11.3, 'M': 5.7, 'F': 5.2, 'P': 8.0,
    'S': 9.2, 'T': 8.6, 'W': 5.4, 'Y': 6.2, 'V': 5.9,
}

# Zamyatnin Van der Waals Volume (Å³)
RESIDUE_VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0,
}

# Formal Charge at pH 7.0
FORMAL_CHARGE = {
    'A': 0.0, 'R': 1.0, 'N': 0.0, 'D': -1.0, 'C': 0.0,
    'Q': 0.0, 'E': -1.0, 'G': 0.0, 'H': 0.1, 'I': 0.0,
    'L': 0.0, 'K': 1.0, 'M': 0.0, 'F': 0.0, 'P': 0.0,
    'S': 0.0, 'T': 0.0, 'W': 0.0, 'Y': 0.0, 'V': 0.0,
}

# Isoelectric Point (pI)
ISOELECTRIC_POINT = {
    'A': 6.00, 'R': 10.76, 'N': 5.41, 'D': 2.77, 'C': 5.07,
    'Q': 5.65, 'E': 3.22, 'G': 5.97, 'H': 7.59, 'I': 6.02,
    'L': 5.98, 'K': 9.74, 'M': 5.74, 'F': 5.48, 'P': 6.30,
    'S': 5.68, 'T': 5.60, 'W': 5.89, 'Y': 5.66, 'V': 5.96,
}

# Molecular Weight (Da)
MOLECULAR_WEIGHT = {
    'A': 89.1, 'R': 174.2, 'N': 132.1, 'D': 133.1, 'C': 121.2,
    'Q': 146.2, 'E': 147.1, 'G': 75.1, 'H': 155.2, 'I': 131.2,
    'L': 131.2, 'K': 146.2, 'M': 149.2, 'F': 165.2, 'P': 115.1,
    'S': 105.1, 'T': 119.1, 'W': 204.2, 'Y': 181.2, 'V': 117.1,
}

# Aromatic Indicator
IS_AROMATIC = {'F': 1.0, 'Y': 1.0, 'W': 1.0, 'H': 0.5}

# Chou-Fasman Secondary Structure Propensities (P_alpha, P_beta)
CHOU_FASMAN_HELIX = {
    'A': 1.42, 'R': 0.98, 'N': 0.67, 'D': 1.01, 'C': 0.70,
    'Q': 1.11, 'E': 1.51, 'G': 0.57, 'H': 1.00, 'I': 1.08,
    'L': 1.21, 'K': 1.16, 'M': 1.45, 'F': 1.13, 'P': 0.57,
    'S': 0.77, 'T': 0.83, 'W': 1.08, 'Y': 0.69, 'V': 1.06,
}

CHOU_FASMAN_SHEET = {
    'A': 0.83, 'R': 0.93, 'N': 0.89, 'D': 0.54, 'C': 1.19,
    'Q': 1.10, 'E': 0.37, 'G': 0.75, 'H': 0.87, 'I': 1.60,
    'L': 1.30, 'K': 0.74, 'M': 1.05, 'F': 1.38, 'P': 0.55,
    'S': 0.75, 'T': 1.19, 'W': 1.37, 'Y': 1.47, 'V': 1.70,
}

# BLOSUM62 Scoring Matrix (diagonal and common substitutions)
BLOSUM62 = {
    ('A', 'A'): 4, ('A', 'R'): -1, ('A', 'N'): -2, ('A', 'D'): -2, ('A', 'C'): 0,
    ('A', 'Q'): -1, ('A', 'E'): -1, ('A', 'G'): 0, ('A', 'H'): -2, ('A', 'I'): -1,
    ('A', 'L'): -1, ('A', 'K'): -1, ('A', 'M'): -1, ('A', 'F'): -2, ('A', 'P'): -1,
    ('A', 'S'): 1, ('A', 'T'): 0, ('A', 'W'): -3, ('A', 'Y'): -2, ('A', 'V'): 0,
    ('R', 'R'): 5, ('R', 'K'): 2, ('R', 'Q'): 1, ('D', 'E'): 2, ('D', 'D'): 6,
    ('E', 'E'): 5, ('K', 'K'): 5, ('I', 'L'): 2, ('I', 'V'): 3, ('L', 'L'): 4,
    ('V', 'V'): 4, ('F', 'Y'): 3, ('F', 'W'): 1, ('F', 'F'): 6, ('W', 'W'): 11,
    ('Y', 'Y'): 7, ('C', 'C'): 9, ('G', 'G'): 6, ('P', 'P'): 7, ('S', 'S'): 4,
    ('T', 'T'): 5, ('N', 'N'): 6, ('Q', 'Q'): 5, ('H', 'H'): 8, ('M', 'M'): 5,
}

AA_LIST = sorted(list(KYTE_DOOLITTLE.keys()))


def get_blosum62_score(wt: str, mut: str) -> float:
    """Returns BLOSUM62 score for a substitution."""
    wt, mut = wt.upper(), mut.upper()
    if (wt, mut) in BLOSUM62:
        return float(BLOSUM62[(wt, mut)])
    elif (mut, wt) in BLOSUM62:
        return float(BLOSUM62[(mut, wt)])
    elif wt == mut:
        return 4.0
    return -2.0  # Default non-conservative penalty


def compute_amino_acid_delta(wt_aa: str, mut_aa: str) -> Dict[str, float]:
    """
    Computes all standard physicochemical property changes for a protein mutation:
        delta = MUT - WT
    """
    wt = wt_aa.upper()
    mut = mut_aa.upper()

    # Hydropathy
    h_wt = KYTE_DOOLITTLE.get(wt, 0.0)
    h_mut = KYTE_DOOLITTLE.get(mut, 0.0)
    delta_h = h_mut - h_wt

    # Polarity
    pol_wt = GRANTHAM_POLARITY.get(wt, 8.0)
    pol_mut = GRANTHAM_POLARITY.get(mut, 8.0)
    delta_pol = pol_mut - pol_wt

    # Volume
    vol_wt = RESIDUE_VOLUME.get(wt, 130.0)
    vol_mut = RESIDUE_VOLUME.get(mut, 130.0)
    delta_vol = vol_mut - vol_wt

    # Charge
    q_wt = FORMAL_CHARGE.get(wt, 0.0)
    q_mut = FORMAL_CHARGE.get(mut, 0.0)
    delta_q = q_mut - q_wt

    # Isoelectric Point
    pi_wt = ISOELECTRIC_POINT.get(wt, 6.0)
    pi_mut = ISOELECTRIC_POINT.get(mut, 6.0)
    delta_pi = pi_mut - pi_wt

    # Molecular Weight
    mw_wt = MOLECULAR_WEIGHT.get(wt, 130.0)
    mw_mut = MOLECULAR_WEIGHT.get(mut, 130.0)
    delta_mw = mw_mut - mw_wt

    # Aromaticity
    arom_wt = IS_AROMATIC.get(wt, 0.0)
    arom_mut = IS_AROMATIC.get(mut, 0.0)
    delta_arom = arom_mut - arom_wt

    # Chou-Fasman Propensities
    cf_h_wt = CHOU_FASMAN_HELIX.get(wt, 1.0)
    cf_h_mut = CHOU_FASMAN_HELIX.get(mut, 1.0)
    delta_cf_h = cf_h_mut - cf_h_wt

    cf_s_wt = CHOU_FASMAN_SHEET.get(wt, 1.0)
    cf_s_mut = CHOU_FASMAN_SHEET.get(mut, 1.0)
    delta_cf_s = cf_s_mut - cf_s_wt

    # Substitution Score
    blosum = get_blosum62_score(wt, mut)

    # Alanine Scan Indicator
    is_to_ala = 1.0 if mut == 'A' and wt != 'A' else 0.0
    is_from_ala = 1.0 if wt == 'A' and mut != 'A' else 0.0

    return {
        'wt_hydropathy': h_wt,
        'mut_hydropathy': h_mut,
        'delta_hydropathy': delta_h,
        'wt_polarity': pol_wt,
        'mut_polarity': pol_mut,
        'delta_polarity': delta_pol,
        'wt_volume': vol_wt,
        'mut_volume': vol_mut,
        'delta_volume': delta_vol,
        'wt_charge': q_wt,
        'mut_charge': q_mut,
        'delta_charge': delta_q,
        'wt_pI': pi_wt,
        'mut_pI': pi_mut,
        'delta_pI': delta_pi,
        'wt_mw': mw_wt,
        'mut_mw': mw_mut,
        'delta_mw': delta_mw,
        'wt_aromatic': arom_wt,
        'mut_aromatic': arom_mut,
        'delta_aromatic': delta_arom,
        'delta_cf_helix': delta_cf_h,
        'delta_cf_sheet': delta_cf_s,
        'blosum62_score': blosum,
        'is_to_alanine': is_to_ala,
        'is_from_alanine': is_from_ala,
    }


def compute_mutation_features_batch(wt_list: List[str], mut_list: List[str]) -> pd.DataFrame:
    """Computes physicochemical property changes for a list of mutations."""
    records = []
    for wt, mut in zip(wt_list, mut_list):
        records.append(compute_amino_acid_delta(wt, mut))
    return pd.DataFrame(records)
