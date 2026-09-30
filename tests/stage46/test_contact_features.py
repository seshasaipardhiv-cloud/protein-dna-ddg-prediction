"""
Tests for src/models/stage46/contact_features.py
Verifies Models 1 through 6 feature representations.
"""

import pytest
import numpy as np
import pandas as pd
from src.models.stage46.contact_features import extract_contact_representations

def test_extract_contact_representations():
    n = 10
    df = pd.DataFrame({
        "total_contacts": np.array([10.0] * n),
        "contacts_CN": np.array([1.0] * n),
        "contacts_OO": np.array([2.0] * n),
        "contacts_NP": np.array([1.0] * n),
        "contacts_NO": np.array([3.0] * n),
        "delta_interface_contacts": np.array([-1.0] * n),
        "delta_donors": np.array([0.0] * n),
        "delta_acceptors": np.array([1.0] * n),
        "delta_hb_sidechain": np.array([0.0] * n),
        "contacts_CC": np.array([4.0] * n),
        "contacts_CO": np.array([2.0] * n),
        "contacts_NN": np.array([0.0] * n),
        "contacts_CP": np.array([1.0] * n),
        "contacts_OP": np.array([1.0] * n),
        "polar_contacts": np.array([4.0] * n),
        "nonpolar_contacts": np.array([6.0] * n),
    })
    y_s41 = np.ones(n)

    reps = extract_contact_representations(df, y_stage41=y_s41)
    
    assert "Model_1_Raw4" in reps
    assert "Model_2_Deltas" in reps
    assert "Model_3_WT_MUT" in reps
    assert "Model_4_NormRatios" in reps
    assert "Model_5_Raw_Deltas" in reps
    assert "Model_6_Contact_Uncertainty" in reps

    X1, names1 = reps["Model_1_Raw4"]
    assert X1.shape == (n, 4)
    np.testing.assert_allclose(X1[:, 0], 0.1) # CN / tot = 1 / 10

    X4, names4 = reps["Model_4_NormRatios"]
    assert X4.shape == (n, 6)
    np.testing.assert_allclose(X4[:, 0], 0.1)
    np.testing.assert_allclose(X4[:, 4], 0.4) # polar / tot
    np.testing.assert_allclose(X4[:, 5], 0.6) # nonpolar / tot
