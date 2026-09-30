"""
Stage 34: Stability & Solvent Accessibility Features
===================================================
Calculates SASA, relative SASA (RSA), ΔASA binding, residue burial,
interface depth, secondary structure, and unfolding energy proxies.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np
import pandas as pd


def compute_stability_features(row: Dict[str, Any]) -> Dict[str, float]:
    """
    Computes stability, desolvation, burial, and secondary structure features.
    """
    rsa_cpx = float(row.get('RSA_complex', 0.2))
    rsa_free = float(row.get('RSA_free', 0.4))
    delta_asa_bind = float(row.get('Delta_ASA_binding', 30.0))

    wt_sasa = float(row.get('WT_SASA_A2', 50.0))
    delta_sasa = float(row.get('Delta_SASA_A2', 0.0))
    mut_sasa = max(0.0, wt_sasa + delta_sasa)

    # Burial classifications
    # Completely buried: RSA < 0.05; Partially exposed: 0.05 <= RSA <= 0.25; Exposed: RSA > 0.25
    is_buried_cpx = 1.0 if rsa_cpx < 0.05 else 0.0
    is_exposed_cpx = 1.0 if rsa_cpx > 0.25 else 0.0
    is_interface_buried = 1.0 if (rsa_free > 0.15 and rsa_cpx < 0.05) else 0.0

    # Secondary structure
    ss_helix = float(row.get('SS_Helix', 0.0))
    ss_sheet = float(row.get('SS_Sheet', 0.0))
    ss_turn = float(row.get('SS_Turn', 0.0))
    ss_coil = float(row.get('SS_Coil', 1.0))

    # Unfolding energy proxy: hydrophobic burial + secondary structure penalty
    unfolding_proxy = 0.025 * delta_asa_bind + 0.5 * ss_helix + 0.3 * ss_sheet

    # Interface solvent exclusion fraction
    interface_exclusion = delta_asa_bind / max(wt_sasa, 1.0)

    return {
        'rsa_complex': rsa_cpx,
        'rsa_free': rsa_free,
        'delta_asa_binding': delta_asa_bind,
        'wt_sasa': wt_sasa,
        'mut_sasa': mut_sasa,
        'delta_sasa': delta_sasa,
        'is_buried_complex': is_buried_cpx,
        'is_exposed_complex': is_exposed_cpx,
        'is_interface_buried': is_interface_buried,
        'interface_exclusion': interface_exclusion,
        'unfolding_proxy': unfolding_proxy,
        'ss_helix': ss_helix,
        'ss_sheet': ss_sheet,
        'ss_turn': ss_turn,
        'ss_coil': ss_coil,
    }


def compute_stability_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Computes stability and solvent accessibility features for all rows in a DataFrame."""
    records = []
    for _, row in df.iterrows():
        records.append(compute_stability_features(row.to_dict()))
    return pd.DataFrame(records)
