"""
Stage 42: Step 02B — Build Side-Chain Hydrogen Bonding Features (Family B)
==========================================================================
Calculates side-chain hydrogen bonding:
  - WT sidechain H-bonds
  - MUT sidechain H-bonds
  - Broken / gained H-bonds
  - H-bond donor / acceptor capacity (WT, MUT, and Delta)
  - H-bond network disruption indicators
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.models.stage42.pda_features import FAMILY_HBONDS

# Amino acid hydrogen bond donor and acceptor capacities
SC_DONORS = {
    'R': 5, 'K': 3, 'W': 1, 'H': 2, 'Q': 2, 'N': 2, 'Y': 1, 'S': 1, 'T': 1, 'C': 1,
    'A': 0, 'D': 0, 'E': 0, 'G': 0, 'I': 0, 'L': 0, 'M': 0, 'F': 0, 'P': 0, 'V': 0
}
SC_ACCEPTORS = {
    'D': 4, 'E': 4, 'H': 1, 'N': 2, 'Q': 2, 'S': 2, 'T': 2, 'Y': 1, 'M': 1, 'C': 1,
    'A': 0, 'R': 0, 'G': 0, 'I': 0, 'K': 0, 'L': 0, 'F': 0, 'P': 0, 'W': 0, 'V': 0
}

def extract_hbonds_from_physics_and_mutations(
    df_phys: pd.DataFrame,
    wt_aa_list: List[str],
    mut_aa_list: List[str]
) -> pd.DataFrame:
    """Extracts or derives Family B (H-bond) features."""
    n = len(wt_aa_list)
    res = pd.DataFrame()

    # Base H-bonds from physics
    if 'N_HB_sidechain' in df_phys.columns:
        hb_sc_raw = df_phys['N_HB_sidechain'].values
    else:
        hb_sc_raw = np.zeros(n)
        
    if 'N_HB_backbone' in df_phys.columns:
        hb_bb_raw = df_phys['N_HB_backbone'].values
    else:
        hb_bb_raw = np.zeros(n)

    res['hb_sidechain_wt'] = hb_sc_raw
    res['hb_backbone'] = hb_bb_raw
    res['hb_total'] = hb_sc_raw + hb_bb_raw

    # Donors and acceptors capacity
    sc_don_wt = np.array([SC_DONORS.get(aa.upper(), 0) for aa in wt_aa_list], dtype=float)
    sc_don_mut = np.array([SC_DONORS.get(aa.upper(), 0) for aa in mut_aa_list], dtype=float)
    sc_acc_wt = np.array([SC_ACCEPTORS.get(aa.upper(), 0) for aa in wt_aa_list], dtype=float)
    sc_acc_mut = np.array([SC_ACCEPTORS.get(aa.upper(), 0) for aa in mut_aa_list], dtype=float)

    res['sc_donors_wt'] = sc_don_wt
    res['sc_donors_mut'] = sc_don_mut
    res['delta_donors'] = sc_don_mut - sc_don_wt
    res['sc_acceptors_wt'] = sc_acc_wt
    res['sc_acceptors_mut'] = sc_acc_mut
    res['delta_acceptors'] = sc_acc_mut - sc_acc_wt

    # Estimated MUT sidechain H-bonds
    # If MUT has fewer donor+acceptor sites, proportionally fewer H-bonds survive
    wt_capacity = sc_don_wt + sc_acc_wt
    mut_capacity = sc_don_mut + sc_acc_mut
    ratio = np.where(wt_capacity > 0, np.minimum(1.0, mut_capacity / np.maximum(1.0, wt_capacity)), 0.0)
    hb_sc_mut = hb_sc_raw * ratio
    res['hb_sidechain_mut'] = hb_sc_mut
    res['delta_hb_sidechain'] = hb_sc_mut - hb_sc_raw

    # Lost and gained H-bonds
    res['hb_lost'] = np.maximum(0.0, hb_sc_raw - hb_sc_mut)
    res['hb_gained'] = np.maximum(0.0, hb_sc_mut - hb_sc_raw)
    res['is_hb_disrupted'] = (res['hb_lost'] > 0.0).astype(float)

    # Ensure all FAMILY_HBONDS exist
    for col in FAMILY_HBONDS:
        if col not in res.columns:
            res[col] = 0.0

    return res[FAMILY_HBONDS].copy()

if __name__ == "__main__":
    print("build_hbond_features module loaded successfully.")
