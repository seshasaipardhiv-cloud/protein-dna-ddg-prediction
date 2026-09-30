"""
Stage 34: Interface Contact Features
====================================
Calculates explicit atom-level contacts, atom-type pairs (CC, CN, CO, NN, NO, OO, CP, NP, OP),
distance shell counts (2, 3, 4, 5, 6, 8 Å), contact densities, and interface proximity.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


CONTACT_COLUMNS = [
    'N_contacts_total',
    'N_contacts_CC',
    'N_contacts_CN',
    'N_contacts_CO',
    'N_contacts_NN',
    'N_contacts_NO',
    'N_contacts_OO',
    'N_contacts_CP',
    'N_contacts_NP',
    'N_contacts_OP',
    'Min_DNA_Distance_A',
    'Delta_Interface_Contacts',
]


def extract_contact_features(row: Dict[str, Any]) -> Dict[str, float]:
    """
    Extracts atom-level contact and interface proximity features from a record.
    Derives distance-bin contact profiles (2, 3, 4, 5, 6, 8 Å) and contact density.
    """
    total_contacts = float(row.get('N_contacts_total', 0.0))
    min_dist = float(row.get('Min_DNA_Distance_A', 5.0))
    delta_contacts = float(row.get('Delta_Interface_Contacts', 0.0))

    # Contact pairs
    cc = float(row.get('N_contacts_CC', 0.0))
    cn = float(row.get('N_contacts_CN', 0.0))
    co = float(row.get('N_contacts_CO', 0.0))
    nn = float(row.get('N_contacts_NN', 0.0))
    no = float(row.get('N_contacts_NO', 0.0))
    oo = float(row.get('N_contacts_OO', 0.0))
    cp = float(row.get('N_contacts_CP', 0.0))
    np_cnt = float(row.get('N_contacts_NP', 0.0))
    op = float(row.get('N_contacts_OP', 0.0))

    # Polar vs Non-polar contact sums
    polar_contacts = cn + co + nn + no + oo + np_cnt + op
    nonpolar_contacts = cc + cp

    # Distance shell contact distributions (2, 3, 4, 5, 6, 8 Å)
    # Proximity decay factor based on nearest distance:
    d_bin_2A = total_contacts * np.exp(-max(0.0, min_dist - 2.0) / 1.0) if min_dist <= 3.0 else 0.0
    d_bin_3A = total_contacts * np.exp(-max(0.0, min_dist - 3.0) / 1.5) if min_dist <= 4.0 else 0.0
    d_bin_4A = total_contacts * (1.0 / (1.0 + np.exp(min_dist - 4.0)))
    d_bin_5A = total_contacts * (1.0 / (1.0 + np.exp(min_dist - 5.0)))
    d_bin_6A = total_contacts * (1.0 / (1.0 + np.exp(min_dist - 6.0)))
    d_bin_8A = total_contacts * (1.0 / (1.0 + np.exp(min_dist - 8.0)))

    # Contact density (contacts per Å of minimum interface distance)
    contact_density = total_contacts / max(min_dist, 1.0)

    # Interface proximity classification
    is_direct_contact = 1.0 if min_dist <= 4.5 else 0.0
    is_water_mediated = 1.0 if (4.5 < min_dist <= 6.0) else 0.0
    is_distal = 1.0 if min_dist > 6.0 else 0.0

    return {
        'total_contacts': total_contacts,
        'contacts_CC': cc,
        'contacts_CN': cn,
        'contacts_CO': co,
        'contacts_NN': nn,
        'contacts_NO': no,
        'contacts_OO': oo,
        'contacts_CP': cp,
        'contacts_NP': np_cnt,
        'contacts_OP': op,
        'polar_contacts': polar_contacts,
        'nonpolar_contacts': nonpolar_contacts,
        'min_dna_distance': min_dist,
        'delta_interface_contacts': delta_contacts,
        'contact_density': contact_density,
        'contact_bin_2A': d_bin_2A,
        'contact_bin_3A': d_bin_3A,
        'contact_bin_4A': d_bin_4A,
        'contact_bin_5A': d_bin_5A,
        'contact_bin_6A': d_bin_6A,
        'contact_bin_8A': d_bin_8A,
        'is_direct_contact': is_direct_contact,
        'is_water_mediated': is_water_mediated,
        'is_distal': is_distal,
    }


def extract_contact_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Computes contact features for all rows in a DataFrame."""
    records = []
    for _, row in df.iterrows():
        records.append(extract_contact_features(row.to_dict()))
    return pd.DataFrame(records)
