"""
Tests for src/models/stage45/protein_mask.py
Verifies strict isolation between protein and DNA mutations.
"""

import pytest
import numpy as np
from src.models.stage45.protein_mask import (
    is_protein_mutation_id,
    build_protein_mask,
    apply_protein_gating,
    audit_mutation_counts
)

def test_is_protein_mutation_id():
    # Explicit P_ prefix
    assert is_protein_mutation_id("P_10MH_A_R106A") is True
    assert is_protein_mutation_id("P_1AZQ_A_V26A") is True
    
    # Explicit D_ prefix
    assert is_protein_mutation_id("D_10MH_B_DA10DT") is False
    assert is_protein_mutation_id("D_1AZQ_C_DG5DC") is False
    
    # Standard protein token
    assert is_protein_mutation_id("1A02_A_K34A") is True
    assert is_protein_mutation_id("K34A") is True

def test_build_protein_mask():
    mids = ["P_mut1", "D_mut2", "P_mut3", "D_mut4", "P_mut5"]
    mask = build_protein_mask(mids)
    np.testing.assert_array_equal(mask, [True, False, True, False, True])

def test_apply_protein_gating():
    y_base = np.array([1.0, 2.0, 3.0, 4.0])
    corr = np.array([0.5, 0.5, 0.5, 0.5])
    is_prot = np.array([True, False, True, False])
    
    y_new = apply_protein_gating(y_base, corr, is_prot)
    expected = np.array([1.5, 2.0, 3.5, 4.0])
    np.testing.assert_allclose(y_new, expected)

def test_audit_mutation_counts():
    is_prot = np.array([True] * 1180 + [False] * 450)
    audit = audit_mutation_counts(is_prot, expected_n_prot=1180, expected_n_dna=450)
    assert audit["n_total"] == 1630
    assert audit["n_protein"] == 1180
    assert audit["n_dna"] == 450
    assert "warning_prot" not in audit
    assert "warning_dna" not in audit
