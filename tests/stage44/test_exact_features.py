"""
Unit tests for Stage 44 official 10-feature vector and provenance matching.
"""

import os
import pandas as pd
import pytest

from src.models.stage44.official_features import (
    OFFICIAL_DS_FEATURES,
    OFFICIAL_SS_FEATURES,
    Gromiha49PropertyTable
)

EXPECTED_DS_ORDER = [
    '37.2',
    '41',
    'CN_mut_1',
    'NP_wild_1_diff',
    'ON',
    'SC_wild_diff',
    'StabilityGroup2_mut',
    'aa:aa_x',
    'diff_donor',
    'helix dipole'
]

def test_feature_order_invariant():
    assert OFFICIAL_DS_FEATURES == EXPECTED_DS_ORDER, "DS feature order must be strictly preserved"

def test_gromiha_table_lookup():
    table = Gromiha49PropertyTable()
    # Ala -> Phe
    # Ala (0.19) - Phe (0.74) = -0.55
    diff = table.get_property_37_diff('A', 'F')
    assert diff == -0.55, f"Expected -0.55, got {diff}"
    
    # Phe mutant coil entropy
    w2 = table.get_property_41_mut('F')
    assert w2 == 0.0, f"Expected 0.0, got {w2}"

def test_feature_match_audit_csv():
    audit_path = 'results/stage44/OFFICIAL_FEATURE_MATCH.csv'
    assert os.path.exists(audit_path), f"Missing {audit_path}"
    df = pd.read_csv(audit_path)
    assert len(df) == 10, f"Expected 10 features, got {len(df)}"
    assert (df['status'] == 'EXACT').all(), "All features must have status EXACT (zero missing, zero partial)"
