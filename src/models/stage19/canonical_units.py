"""
Stage 19: Authoritative Thermodynamic Sign & Unit Audit Engine
=============================================================
Per Stage 19 Section 13:
Enforces strict physical sign and unit consistency across all data sources
and interaction energy terms.

Conventions:
  Canonical Target: ΔΔG = ΔG_MUT - ΔG_WT in kcal/mol.
  Positive ΔΔG (> 0): destabilizing mutation (weaker binding).
  Negative ΔΔG (< 0): stabilizing mutation (stronger binding).
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Union

# Authoritative conversion registry
UNIT_AUDIT_TABLE = [
    {
        "source": "project_standard",
        "raw_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "raw_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0,
        "sign_flip": False,
        "description": "Native project convention: positive indicates loss of affinity."
    },
    {
        "source": "coulomb_elec_si",
        "raw_convention": "Electrostatic interaction energy",
        "raw_unit": "kJ/mol",
        "canonical_convention": "ΔΔG contribution",
        "canonical_unit": "kcal/mol",
        "multiplier": 0.239006, # 1 kJ = 0.239006 kcal
        "sign_flip": False,
        "description": "SI units converted to kcal/mol."
    },
    {
        "source": "rosetta_reu",
        "raw_convention": "Rosetta Energy Units (REU)",
        "raw_unit": "REU",
        "canonical_convention": "ΔΔG contribution",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0, # Calibrated standard linear scale
        "sign_flip": False,
        "description": "REU roughly corresponds to kcal/mol."
    },
    {
        "source": "foldx_ddg",
        "raw_convention": "FoldX ΔΔG = ΔG_MUT - ΔG_WT",
        "raw_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0,
        "sign_flip": False,
        "description": "FoldX uses identical destabilizing positive sign in kcal/mol."
    },
    {
        "source": "sampdi_score",
        "raw_convention": "SAMPDI ΔΔG",
        "raw_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0,
        "sign_flip": False,
        "description": "Standard literature benchmark kcal/mol."
    },
    {
        "source": "reverse_affinity_kd",
        "raw_convention": "RT ln(Kd_mut / Kd_wt)",
        "raw_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0,
        "sign_flip": False,
        "description": "Thermodynamic ΔΔG = RT * ln(Kd_mut / Kd_wt)."
    },
    {
        "source": "inverse_stabilizing",
        "raw_convention": "ΔΔG = ΔG_WT - ΔG_MUT",
        "raw_unit": "kcal/mol",
        "canonical_convention": "ΔΔG = ΔG_MUT - ΔG_WT",
        "canonical_unit": "kcal/mol",
        "multiplier": 1.0,
        "sign_flip": True,
        "description": "Inverted convention negated to match project standard."
    }
]


def get_audit_table_df() -> pd.DataFrame:
    """Returns the canonical audit table as a pandas DataFrame."""
    return pd.DataFrame(UNIT_AUDIT_TABLE)


def canonicalize_delta_delta_g(
    val: Union[float, np.ndarray, pd.Series],
    source: str = "project_standard",
    raw_unit: str = "kcal/mol"
) -> Union[float, np.ndarray, pd.Series]:
    """
    Canonicalizes ΔΔG values into project-standard kcal/mol (positive = destabilizing).
    """
    match = None
    for entry in UNIT_AUDIT_TABLE:
        if entry["source"] == source:
            match = entry
            break
            
    if match is None:
        # Fallback to direct conversion if unit is kJ/mol
        if raw_unit.lower() in ["kj/mol", "kj"]:
            mult = 0.239006
            flip = False
        else:
            mult = 1.0
            flip = False
    else:
        mult = match["multiplier"]
        flip = match["sign_flip"]
        
    out = np.array(val, dtype=np.float64) * mult
    if flip:
        out = -out
        
    if isinstance(val, (float, int, np.floating)):
        return float(out)
    return out
