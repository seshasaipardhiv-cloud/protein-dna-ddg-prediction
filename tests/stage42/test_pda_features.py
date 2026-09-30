"""
Unit Tests for Stage 42 Feature Extraction & Processing
"""

import pytest
import numpy as np
import pandas as pd

from src.models.stage42.pda_features import (
    FEATURE_FAMILIES, ALL_PAPER_FEATURES,
    get_feature_subset, transform_wt_mut_representation
)
from scripts.stage42_pda_mutpred_parity.build_physchem_features import extract_physchem_features

def test_feature_families_integrity():
    """Verify all 5 published feature families are defined and contain expected counts."""
    assert 'contacts' in FEATURE_FAMILIES
    assert 'hbonds' in FEATURE_FAMILIES
    assert 'physchem' in FEATURE_FAMILIES
    assert 'unfolding' in FEATURE_FAMILIES
    assert 'structural' in FEATURE_FAMILIES

    assert len(FEATURE_FAMILIES['contacts']) == 24
    assert len(FEATURE_FAMILIES['hbonds']) == 14
    assert len(FEATURE_FAMILIES['physchem']) == 26
    assert len(FEATURE_FAMILIES['unfolding']) == 8
    assert len(FEATURE_FAMILIES['structural']) == 18
    assert len(ALL_PAPER_FEATURES) == 90


def test_physchem_extraction():
    """Verify physicochemical properties are calculated accurately and mutation-aware."""
    wt = ['A', 'R', 'D']
    mut = ['R', 'A', 'K']
    df = extract_physchem_features(wt, mut)

    assert df.shape == (3, 26)
    assert not df.isna().any().any()
    # A -> R charge change: 1 - 0 = +1
    assert df.loc[0, 'delta_charge'] == 1.0
    # R -> A charge change: 0 - 1 = -1
    assert df.loc[1, 'delta_charge'] == -1.0


def test_wt_mut_representation_modes():
    """Verify representation transformers: wt_only, mut_only, delta, abs_delta."""
    mock_df = pd.DataFrame({
        'wt_hydropathy': [1.8, -4.5],
        'mut_hydropathy': [-4.5, 1.8],
        'delta_hydropathy': [-6.3, 6.3],
        'total_contacts': [10.0, 5.0],
    })

    df_wt = transform_wt_mut_representation(mock_df, 'wt_only')
    assert 'wt_hydropathy' in df_wt.columns
    assert 'mut_hydropathy' not in df_wt.columns

    df_delta = transform_wt_mut_representation(mock_df, 'delta')
    assert 'delta_hydropathy' in df_delta.columns
    assert 'wt_hydropathy' not in df_delta.columns

    df_abs = transform_wt_mut_representation(mock_df, 'abs_delta')
    assert 'abs_delta_hydropathy' in df_abs.columns
    assert (df_abs['abs_delta_hydropathy'] >= 0).all()
