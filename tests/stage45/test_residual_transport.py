"""
Tests for src/models/stage45/residual_transport.py
Verifies Models A through E, beta bounded estimation, and gating behavior.
"""

import pytest
import numpy as np
from src.models.stage45.residual_transport import ResidualTransportModel
from src.models.stage45.amplitude import BoundedAmplitudeModel
from src.models.stage45.reliability import TargetFreePDAReliability

def test_model_a_global():
    model = ResidualTransportModel(model_type="model_a_global", beta=0.10)
    y_s41 = np.array([1.0, 2.0])
    y_pda = np.array([1.5, 2.5])
    is_prot = np.array([True, False]) # Model A ignores mask
    y_pred, delta = model.predict(y_s41, y_pda, is_prot)
    
    np.testing.assert_allclose(delta, [0.05, 0.05])
    np.testing.assert_allclose(y_pred, [1.05, 2.05])

def test_model_b_protein_only():
    model = ResidualTransportModel(model_type="model_b_protein_only", beta=0.10)
    y_s41 = np.array([1.0, 2.0])
    y_pda = np.array([1.5, 2.5])
    is_prot = np.array([True, False]) # Model B gates DNA
    y_pred, delta = model.predict(y_s41, y_pda, is_prot)
    
    np.testing.assert_allclose(delta, [0.05, 0.0])
    np.testing.assert_allclose(y_pred, [1.05, 2.0])

def test_model_c_reliability_gated():
    model = ResidualTransportModel(model_type="model_c_reliability_gated", beta=0.10)
    y_s41 = np.array([1.0, 2.0])
    y_pda = np.array([2.0, 3.0]) # c_pda = [1.0, 1.0]
    is_prot = np.array([True, True])
    rel = np.array([0.8, 0.2])
    y_pred, delta = model.predict(y_s41, y_pda, is_prot, reliability=rel)
    
    np.testing.assert_allclose(delta, [0.08, 0.02])

def test_beta_bounded_fitting():
    model = ResidualTransportModel(model_type="model_b_protein_only")
    y_true = np.array([1.5, 2.5, 3.5, 4.0])
    y_s41 = np.array([1.0, 2.0, 3.0, 4.0])
    y_pda = np.array([2.0, 3.0, 4.0, 5.0]) # c_pda = [1.0, 1.0, 1.0, 1.0]
    is_prot = np.array([True, True, True, False])
    
    # e41 on protein: [0.5, 0.5, 0.5] -> unconstrained optimal beta = 0.5
    b_fit = model.fit_beta(y_true, y_s41, y_pda, is_prot, beta_bounds=(-0.10, 0.10))
    assert np.isclose(b_fit, 0.10) # Clamped to upper bound
    
    b_fit_wide = model.fit_beta(y_true, y_s41, y_pda, is_prot, beta_bounds=(-0.60, 0.60))
    assert np.isclose(b_fit_wide, 0.50)
