"""
Stage 34: Side-Chain & Backbone Hydrogen Bond Features
======================================================
Implements explicit H-bond calculations (WT, MUT, lost, gained,
donor changes, acceptor changes) prioritized by PDA-MutPred.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


# Side-chain H-bond donor counts
SC_DONORS = {
    'R': 5, 'K': 3, 'H': 2, 'N': 2, 'Q': 2,
    'S': 1, 'T': 1, 'Y': 1, 'W': 1, 'C': 1,
    'D': 0, 'E': 0, 'M': 0, 'A': 0, 'V': 0,
    'L': 0, 'I': 0, 'P': 0, 'F': 0, 'G': 0,
}

# Side-chain H-bond acceptor counts
SC_ACCEPTORS = {
    'D': 4, 'E': 4, 'N': 2, 'Q': 2, 'S': 2,
    'T': 2, 'H': 1, 'Y': 1, 'C': 1, 'M': 1,
    'R': 0, 'K': 0, 'W': 0, 'A': 0, 'V': 0,
    'L': 0, 'I': 0, 'P': 0, 'F': 0, 'G': 0,
}


def compute_hbond_features(row: Dict[str, Any], wt_aa: str = '', mut_aa: str = '') -> Dict[str, float]:
    """
    Computes hydrogen bonding features for WT and mutant states.
    """
    wt = (wt_aa or str(row.get('wild_type', 'A'))).upper()
    mut = (mut_aa or str(row.get('mutant', 'A'))).upper()

    # Base structural H-bonds from crystal interface
    hb_sc = float(row.get('N_HB_sidechain', 0.0))
    hb_bb = float(row.get('N_HB_backbone', 0.0))
    hb_total = hb_sc + hb_bb

    # Sidechain donor & acceptor capacity
    wt_donors = float(SC_DONORS.get(wt, 0))
    mut_donors = float(SC_DONORS.get(mut, 0))
    delta_donors = mut_donors - wt_donors

    wt_acceptors = float(SC_ACCEPTORS.get(wt, 0))
    mut_acceptors = float(SC_ACCEPTORS.get(mut, 0))
    delta_acceptors = mut_acceptors - wt_acceptors

    # Estimated mutant side-chain H-bonds based on capacity ratio
    if wt_donors + wt_acceptors > 0:
        ratio = (mut_donors + mut_acceptors) / (wt_donors + wt_acceptors)
        mut_hb_sc = hb_sc * min(ratio, 2.0)
    else:
        # Alanine or nonpolar mutated to polar
        mut_hb_sc = hb_sc + min(mut_donors + mut_acceptors, 2.0) * 0.5

    delta_hb_sc = mut_hb_sc - hb_sc
    hb_lost = max(0.0, -delta_hb_sc)
    hb_gained = max(0.0, delta_hb_sc)

    # Disruption indicator: mutating a residue that forms sidechain H-bonds to Ala/nonpolar
    is_hb_disrupted = 1.0 if (hb_sc > 0 and mut in {'A', 'V', 'L', 'I', 'F', 'P'}) else 0.0

    return {
        'hb_sidechain_wt': hb_sc,
        'hb_sidechain_mut': mut_hb_sc,
        'delta_hb_sidechain': delta_hb_sc,
        'hb_backbone': hb_bb,
        'hb_total': hb_total,
        'hb_lost': hb_lost,
        'hb_gained': hb_gained,
        'sc_donors_wt': wt_donors,
        'sc_donors_mut': mut_donors,
        'delta_donors': delta_donors,
        'sc_acceptors_wt': wt_acceptors,
        'sc_acceptors_mut': mut_acceptors,
        'delta_acceptors': delta_acceptors,
        'is_hb_disrupted': is_hb_disrupted,
    }


def compute_hbond_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Computes H-bond features for all rows in a DataFrame."""
    records = []
    for _, row in df.iterrows():
        r_dict = row.to_dict()
        wt = str(r_dict.get('wild_type', r_dict.get('wt_entity', 'A')))
        mut = str(r_dict.get('mutant', r_dict.get('mut_entity', 'A')))
        records.append(compute_hbond_features(r_dict, wt, mut))
    return pd.DataFrame(records)
