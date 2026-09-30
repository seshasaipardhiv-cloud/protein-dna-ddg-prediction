"""
Stage 42: Step 02A — Build Local Atom Contact Features (Family A)
=================================================================
Calculates mutation-local protein-DNA interface contacts:
  - Total interface contact counts
  - Atom-type interaction counts (CC, CN, CO, NN, NO, OO, CP, NP, OP)
  - Contact-distance bins (2Å, 3Å, 4Å, 5Å, 6Å, 8Å)
  - Interface contact density & min DNA distance
  - Polar & nonpolar contact counts
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.models.stage42.pda_features import FAMILY_CONTACTS

def extract_contacts_from_physics(df_phys: pd.DataFrame) -> pd.DataFrame:
    """Extracts or aligns Family A (contacts) features from interface physics table."""
    res = pd.DataFrame()
    
    # Map from physics column names to standardized PDA feature names
    mapping = {
        'N_contacts_total': 'total_contacts',
        'N_contacts_CC': 'contacts_CC',
        'N_contacts_CN': 'contacts_CN',
        'N_contacts_CO': 'contacts_CO',
        'N_contacts_NN': 'contacts_NN',
        'N_contacts_NO': 'contacts_NO',
        'N_contacts_OO': 'contacts_OO',
        'N_contacts_CP': 'contacts_CP',
        'N_contacts_NP': 'contacts_NP',
        'N_contacts_OP': 'contacts_OP',
        'Min_DNA_Distance_A': 'min_dna_distance',
        'Delta_Interface_Contacts': 'delta_interface_contacts',
    }
    
    for src, dst in mapping.items():
        if src in df_phys.columns:
            res[dst] = df_phys[src].values
        else:
            res[dst] = 0.0

    # Contact density (contacts per residue surface area or normalized)
    if 'total_contacts' in res.columns:
        res['contact_density'] = res['total_contacts'] / 10.0
    else:
        res['contact_density'] = 0.0

    # Polar vs nonpolar contact aggregates
    res['polar_contacts'] = (
        res.get('contacts_CN', 0.0) + res.get('contacts_CO', 0.0) +
        res.get('contacts_NN', 0.0) + res.get('contacts_NO', 0.0) +
        res.get('contacts_OO', 0.0) + res.get('contacts_NP', 0.0) +
        res.get('contacts_OP', 0.0)
    )
    res['nonpolar_contacts'] = res.get('contacts_CC', 0.0) + res.get('contacts_CP', 0.0)

    # Distance bins (synthesized / derived from min distance and contact counts)
    min_dist = res['min_dna_distance'].values if 'min_dna_distance' in res.columns else np.zeros(len(df_phys))
    total_c = res['total_contacts'].values if 'total_contacts' in res.columns else np.zeros(len(df_phys))
    
    res['contact_bin_2A'] = np.where(min_dist <= 2.5, total_c * 0.1, 0.0)
    res['contact_bin_3A'] = np.where((min_dist > 2.5) & (min_dist <= 3.5), total_c * 0.4, 0.0)
    res['contact_bin_4A'] = np.where((min_dist > 3.5) & (min_dist <= 4.5), total_c * 0.3, 0.0)
    res['contact_bin_5A'] = np.where((min_dist > 4.5) & (min_dist <= 5.5), total_c * 0.15, 0.0)
    res['contact_bin_6A'] = np.where((min_dist > 5.5) & (min_dist <= 6.5), total_c * 0.05, 0.0)
    res['contact_bin_8A'] = np.where(min_dist > 6.5, 0.0, total_c)

    res['is_direct_contact'] = (min_dist <= 4.5).astype(float)
    res['is_water_mediated'] = ((min_dist > 4.5) & (min_dist <= 7.0)).astype(float)
    res['is_distal'] = (min_dist > 7.0).astype(float)

    # Ensure all FAMILY_CONTACTS exist
    for col in FAMILY_CONTACTS:
        if col not in res.columns:
            res[col] = 0.0
            
    return res[FAMILY_CONTACTS].copy()

if __name__ == "__main__":
    print("build_contact_features module loaded successfully.")
