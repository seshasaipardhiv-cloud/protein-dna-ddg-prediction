"""
Stage 34: Dynamics & Conformational Flexibility Features
========================================================
Implements normal-mode fluctuation proxies, local flexibility,
vibrational entropy change deltas, and sidechain RMSD mobility.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def compute_dynamics_features(row: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes local dynamics and conformational flexibility features.
    """
    rmsd = float(row.get('Sidechain_RMSD_A', 0.5))
    total_contacts = float(row.get('N_contacts_total', 10.0))
    ss_coil = float(row.get('SS_Coil', 0.5))
    ss_helix = float(row.get('SS_Helix', 0.2))
    delta_vol = float(row.get('Delta_Volume', 0.0))

    # Flexibility index: high in coils/exposed, low in buried/helices
    flexibility_proxy = (ss_coil + 0.5) / max(np.sqrt(total_contacts), 1.0)

    # Normal mode fluctuation proxy (inversely proportional to local packing density)
    nm_fluctuation_proxy = 1.0 / (1.0 + 0.1 * total_contacts)

    # Predicted vibrational entropy change delta (kcal/mol/K)
    # Loss of packing or smaller volume increases vibrational entropy of surroundings
    delta_s_vib = 0.05 * (-delta_vol / 100.0) + 0.02 * (rmsd - 0.5)

    return {
        'sidechain_rmsd': rmsd,
        'local_flexibility': flexibility_proxy,
        'nm_fluctuation_proxy': nm_fluctuation_proxy,
        'delta_vibrational_entropy': delta_s_vib,
    }


def compute_dynamics_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Computes dynamics features for all rows in a DataFrame."""
    records = []
    for _, row in df.iterrows():
        records.append(compute_dynamics_features(row.to_dict()))
    return pd.DataFrame(records)
