"""
Stage 42: Step 02E — Build Structural & Network Features (Family E)
===================================================================
Calculates solvent accessibility, secondary structure, and graph network metrics:
  - Relative Solvent Accessibility (RSA complex, RSA free, Delta ASA binding)
  - Solvent Accessible Surface Area (WT SASA, MUT SASA, Delta SASA)
  - Burial / exposure status (complex and interface)
  - Secondary structure one-hot encoding (Helix, Sheet, Turn, Coil)
  - Residue Interaction Network (RIN) metrics: Degree, Closeness, Betweenness
  - Network hub indicator
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.models.stage42.pda_features import FAMILY_STRUCTURAL

def extract_structural_features(df_phys: pd.DataFrame) -> pd.DataFrame:
    """Extracts or aligns Family E (structural & network) features."""
    res = pd.DataFrame()
    
    # Solvent accessibility
    res['rsa_complex'] = df_phys['RSA_complex'].values if 'RSA_complex' in df_phys.columns else 0.0
    res['rsa_free'] = df_phys['RSA_free'].values if 'RSA_free' in df_phys.columns else 0.0
    res['delta_asa_binding'] = df_phys['Delta_ASA_binding'].values if 'Delta_ASA_binding' in df_phys.columns else 0.0

    res['wt_sasa'] = df_phys['WT_SASA_A2'].values if 'WT_SASA_A2' in df_phys.columns else 0.0
    res['delta_sasa'] = df_phys['Delta_SASA_A2'].values if 'Delta_SASA_A2' in df_phys.columns else 0.0
    res['mut_sasa'] = res['wt_sasa'] + res['delta_sasa']

    # Burial / exposure indicators
    res['is_buried_complex'] = (res['rsa_complex'] < 0.15).astype(float)
    res['is_exposed_complex'] = (res['rsa_complex'] >= 0.15).astype(float)
    res['is_interface_buried'] = ((res['rsa_free'] >= 0.15) & (res['rsa_complex'] < 0.15)).astype(float)
    res['interface_exclusion'] = np.maximum(0.0, res['rsa_free'] - res['rsa_complex'])

    # Secondary structure
    res['ss_helix'] = df_phys['SS_Helix'].values if 'SS_Helix' in df_phys.columns else 0.0
    res['ss_sheet'] = df_phys['SS_Sheet'].values if 'SS_Sheet' in df_phys.columns else 0.0
    res['ss_turn'] = df_phys['SS_Turn'].values if 'SS_Turn' in df_phys.columns else 0.0
    res['ss_coil'] = df_phys['SS_Coil'].values if 'SS_Coil' in df_phys.columns else 0.0

    # RIN network centrality
    res['rin_degree'] = df_phys['RIN_Degree'].values if 'RIN_Degree' in df_phys.columns else 0.0
    res['rin_closeness'] = df_phys['RIN_Closeness'].values if 'RIN_Closeness' in df_phys.columns else 0.0
    res['rin_betweenness'] = df_phys['RIN_Betweenness'].values if 'RIN_Betweenness' in df_phys.columns else 0.0
    res['is_network_hub'] = (res['rin_degree'] > np.median(res['rin_degree'])).astype(float)

    for col in FAMILY_STRUCTURAL:
        if col not in res.columns:
            res[col] = 0.0

    return res[FAMILY_STRUCTURAL].copy()

if __name__ == "__main__":
    print("build_structural_features module loaded successfully.")
