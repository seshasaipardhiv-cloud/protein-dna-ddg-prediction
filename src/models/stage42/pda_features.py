"""
Stage 42: PDA-MutPred Feature Bank Definition & Processing
==========================================================
Defines the 5 core published feature families:
  A. Local Atom Contacts
  B. Side-Chain Hydrogen Bonding
  C. Amino-Acid Physicochemistry (WT, MUT, and Delta)
  D. Unfolding / Stability Free Energy
  E. Structural & Network Environment Features

Includes representation transformers for WT, MUT, WT+MUT, MUT-WT, and |MUT-WT|.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd

# Family A: Local Atom Contacts
FAMILY_CONTACTS = [
    'total_contacts', 'contacts_CC', 'contacts_CN', 'contacts_CO',
    'contacts_NN', 'contacts_NO', 'contacts_OO', 'contacts_CP',
    'contacts_NP', 'contacts_OP', 'polar_contacts', 'nonpolar_contacts',
    'min_dna_distance', 'delta_interface_contacts', 'contact_density',
    'contact_bin_2A', 'contact_bin_3A', 'contact_bin_4A', 'contact_bin_5A',
    'contact_bin_6A', 'contact_bin_8A', 'is_direct_contact', 'is_water_mediated',
    'is_distal'
]

# Family B: Side-Chain Hydrogen Bonding
FAMILY_HBONDS = [
    'hb_sidechain_wt', 'hb_sidechain_mut', 'delta_hb_sidechain',
    'hb_backbone', 'hb_total', 'hb_lost', 'hb_gained',
    'sc_donors_wt', 'sc_donors_mut', 'delta_donors',
    'sc_acceptors_wt', 'sc_acceptors_mut', 'delta_acceptors',
    'is_hb_disrupted'
]

# Family C: Amino-Acid Physicochemistry
FAMILY_PHYSCHEM = [
    'wt_hydropathy', 'mut_hydropathy', 'delta_hydropathy',
    'wt_polarity', 'mut_polarity', 'delta_polarity',
    'wt_volume', 'mut_volume', 'delta_volume',
    'wt_charge', 'mut_charge', 'delta_charge',
    'wt_pI', 'mut_pI', 'delta_pI',
    'wt_mw', 'mut_mw', 'delta_mw',
    'wt_aromatic', 'mut_aromatic', 'delta_aromatic',
    'delta_cf_helix', 'delta_cf_sheet', 'blosum62_score',
    'is_to_alanine', 'is_from_alanine'
]

# Family D: Unfolding / Stability Energy
FAMILY_UNFOLDING = [
    'delta_vdw_energy', 'delta_elec_energy', 'e_contact_potential',
    'total_delta_energy', 'raw_severe_clashes', 'relaxed_severe_clashes',
    'delta_severe_clashes', 'unfolding_proxy'
]

# Family E: Structural Features & Network Centrality
FAMILY_STRUCTURAL = [
    'rsa_complex', 'rsa_free', 'delta_asa_binding',
    'wt_sasa', 'mut_sasa', 'delta_sasa',
    'is_buried_complex', 'is_exposed_complex', 'is_interface_buried',
    'interface_exclusion', 'ss_helix', 'ss_sheet', 'ss_turn', 'ss_coil',
    'rin_degree', 'rin_closeness', 'rin_betweenness', 'is_network_hub'
]

FEATURE_FAMILIES = {
    'contacts': FAMILY_CONTACTS,
    'hbonds': FAMILY_HBONDS,
    'physchem': FAMILY_PHYSCHEM,
    'unfolding': FAMILY_UNFOLDING,
    'structural': FAMILY_STRUCTURAL,
}

ALL_PAPER_FEATURES = (
    FAMILY_CONTACTS + FAMILY_HBONDS + FAMILY_PHYSCHEM +
    FAMILY_UNFOLDING + FAMILY_STRUCTURAL
)


def get_feature_subset(df: pd.DataFrame, family_names: List[str]) -> pd.DataFrame:
    """Returns columns matching the requested feature families that exist in df."""
    cols = []
    for fam in family_names:
        if fam in FEATURE_FAMILIES:
            for c in FEATURE_FAMILIES[fam]:
                if c in df.columns and c not in cols:
                    cols.append(c)
    return df[cols].copy()


def transform_wt_mut_representation(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """
    Transforms the feature DataFrame according to WT/MUT representation modes:
      - 'wt_only': keeps only WT properties
      - 'mut_only': keeps only MUT properties
      - 'wt_mut': keeps both WT and MUT
      - 'delta': keeps delta (MUT - WT) features
      - 'abs_delta': takes absolute value of delta features
      - 'full': keeps everything
    """
    if mode == 'full':
        return df.copy()

    # Identify wt, mut, and delta column stems
    wt_cols = [c for c in df.columns if c.startswith('wt_') or '_wt' in c]
    mut_cols = [c for c in df.columns if c.startswith('mut_') or '_mut' in c]
    delta_cols = [c for c in df.columns if c.startswith('delta_') or '_delta' in c or 'diff_' in c]
    other_cols = [c for c in df.columns if c not in wt_cols and c not in mut_cols and c not in delta_cols]

    if mode == 'wt_only':
        selected = wt_cols + other_cols
        return df[selected].copy()
    elif mode == 'mut_only':
        selected = mut_cols + other_cols
        return df[selected].copy()
    elif mode == 'wt_mut':
        selected = wt_cols + mut_cols + other_cols
        return df[selected].copy()
    elif mode == 'delta':
        selected = delta_cols + other_cols
        return df[selected].copy()
    elif mode == 'abs_delta':
        res = df[other_cols].copy()
        for c in delta_cols:
            res[f"abs_{c}"] = df[c].abs()
        return res
    else:
        raise ValueError(f"Unknown mode: {mode}")
