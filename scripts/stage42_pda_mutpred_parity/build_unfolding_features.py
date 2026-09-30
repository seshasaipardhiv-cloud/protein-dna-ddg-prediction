"""
Stage 42: Step 02D — Build Unfolding & Stability Energy Features (Family D)
===========================================================================
Calculates free energy and structural stability descriptors:
  - Delta van der Waals energy
  - Delta electrostatic energy
  - Statistical contact potential (Gromiha potential matrix)
  - Severe clash counts (raw, relaxed, and delta)
  - Unfolding free energy surrogate (FoldX proxy)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.models.stage42.pda_features import FAMILY_UNFOLDING

def extract_unfolding_features(df_phys: pd.DataFrame) -> pd.DataFrame:
    """Extracts or aligns Family D (unfolding/stability) features."""
    res = pd.DataFrame()
    
    # Map from physics columns
    res['delta_vdw_energy'] = df_phys['Delta_vdW_Energy'].values if 'Delta_vdW_Energy' in df_phys.columns else 0.0
    res['delta_elec_energy'] = df_phys['Delta_Elec_Energy'].values if 'Delta_Elec_Energy' in df_phys.columns else 0.0
    res['e_contact_potential'] = df_phys['E_contact_potential'].values if 'E_contact_potential' in df_phys.columns else 0.0

    # Total energetic delta
    res['total_delta_energy'] = res['delta_vdw_energy'] + res['delta_elec_energy'] + res['e_contact_potential']

    # Severe clashes
    res['raw_severe_clashes'] = df_phys['Raw_Severe_Clashes'].values if 'Raw_Severe_Clashes' in df_phys.columns else 0.0
    res['relaxed_severe_clashes'] = df_phys['Relaxed_Severe_Clashes'].values if 'Relaxed_Severe_Clashes' in df_phys.columns else 0.0
    res['delta_severe_clashes'] = res['relaxed_severe_clashes'] - res['raw_severe_clashes']

    # Unfolding proxy: combination of energetic terms and steric stress
    res['unfolding_proxy'] = (
        0.4 * res['delta_vdw_energy'] +
        0.3 * res['delta_elec_energy'] +
        0.2 * res['e_contact_potential'] +
        0.1 * res['raw_severe_clashes']
    )

    for col in FAMILY_UNFOLDING:
        if col not in res.columns:
            res[col] = 0.0

    return res[FAMILY_UNFOLDING].copy()

if __name__ == "__main__":
    print("build_unfolding_features module loaded successfully.")
