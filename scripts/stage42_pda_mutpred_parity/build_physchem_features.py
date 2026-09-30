"""
Stage 42: Step 02C — Build Amino-Acid Physicochemistry Features (Family C)
==========================================================================
Encodes mutation-aware WT -> MUT physicochemical properties:
  - Hydropathy (Kyte-Doolittle)
  - Polarity (Grantham)
  - Volume & Molecular Weight
  - Charge & Isoelectric Point (pI)
  - Aromaticity & Conformational Propensities (Helix, Sheet)
  - BLOSUM62 score
  - Alanine scanning indicators
Explicitly includes WT, MUT, and MUT - WT differences.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any
from src.models.stage42.pda_features import FAMILY_PHYSCHEM
from src.models.stage34.mutation_features import (
    KYTE_DOOLITTLE, GRANTHAM_POLARITY, RESIDUE_VOLUME,
    FORMAL_CHARGE, ISOELECTRIC_POINT, MOLECULAR_WEIGHT,
    CHOU_FASMAN_HELIX, CHOU_FASMAN_SHEET, get_blosum62_score
)

AROMATIC_AMINO_ACIDS = {'F', 'Y', 'W', 'H'}

def extract_physchem_features(
    wt_aa_list: List[str],
    mut_aa_list: List[str]
) -> pd.DataFrame:
    """Computes all Family C physicochemical features for WT and MUT."""
    n = len(wt_aa_list)
    records = []
    
    for wt_raw, mut_raw in zip(wt_aa_list, mut_aa_list):
        wt = str(wt_raw).upper().strip()
        mut = str(mut_raw).upper().strip()

        wt_hydro = KYTE_DOOLITTLE.get(wt, 0.0)
        mut_hydro = KYTE_DOOLITTLE.get(mut, 0.0)
        
        wt_pol = GRANTHAM_POLARITY.get(wt, 8.0)
        mut_pol = GRANTHAM_POLARITY.get(mut, 8.0)

        wt_vol = RESIDUE_VOLUME.get(wt, 120.0)
        mut_vol = RESIDUE_VOLUME.get(mut, 120.0)

        wt_chg = float(FORMAL_CHARGE.get(wt, 0))
        mut_chg = float(FORMAL_CHARGE.get(mut, 0))

        wt_pi = ISOELECTRIC_POINT.get(wt, 6.0)
        mut_pi = ISOELECTRIC_POINT.get(mut, 6.0)

        wt_mw = MOLECULAR_WEIGHT.get(wt, 120.0)
        mut_mw = MOLECULAR_WEIGHT.get(mut, 120.0)

        wt_aro = 1.0 if wt in AROMATIC_AMINO_ACIDS else 0.0
        mut_aro = 1.0 if mut in AROMATIC_AMINO_ACIDS else 0.0

        d_helix = CHOU_FASMAN_HELIX.get(mut, 1.0) - CHOU_FASMAN_HELIX.get(wt, 1.0)
        d_sheet = CHOU_FASMAN_SHEET.get(mut, 1.0) - CHOU_FASMAN_SHEET.get(wt, 1.0)

        b62 = float(get_blosum62_score(wt, mut))
        to_ala = 1.0 if mut == 'A' else 0.0
        from_ala = 1.0 if wt == 'A' else 0.0

        records.append({
            'wt_hydropathy': wt_hydro,
            'mut_hydropathy': mut_hydro,
            'delta_hydropathy': mut_hydro - wt_hydro,
            'wt_polarity': wt_pol,
            'mut_polarity': mut_pol,
            'delta_polarity': mut_pol - wt_pol,
            'wt_volume': wt_vol,
            'mut_volume': mut_vol,
            'delta_volume': mut_vol - wt_vol,
            'wt_charge': wt_chg,
            'mut_charge': mut_chg,
            'delta_charge': mut_chg - wt_chg,
            'wt_pI': wt_pi,
            'mut_pI': mut_pi,
            'delta_pI': mut_pi - wt_pi,
            'wt_mw': wt_mw,
            'mut_mw': mut_mw,
            'delta_mw': mut_mw - wt_mw,
            'wt_aromatic': wt_aro,
            'mut_aromatic': mut_aro,
            'delta_aromatic': mut_aro - wt_aro,
            'delta_cf_helix': d_helix,
            'delta_cf_sheet': d_sheet,
            'blosum62_score': b62,
            'is_to_alanine': to_ala,
            'is_from_alanine': from_ala,
        })

    df = pd.DataFrame(records)
    for col in FAMILY_PHYSCHEM:
        if col not in df.columns:
            df[col] = 0.0
    return df[FAMILY_PHYSCHEM].copy()

if __name__ == "__main__":
    print("build_physchem_features module loaded successfully.")
