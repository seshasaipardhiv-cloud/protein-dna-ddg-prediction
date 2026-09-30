"""
Tests for src/models/stage46/residual_specialist.py
Verifies specialist regression training and bounded beta estimation.
"""

import pytest
import numpy as np
from src.models.stage46.residual_specialist import ContactResidualSpecialist

def test_specialist_fitting():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)
    e41 = 0.5 * X[:, 0] - 0.2 * X[:, 1] + 0.1 * rng.randn(50)

    for fam in ["ridge", "elastic_net", "huber"]:
        spec = ContactResidualSpecialist(model_family=fam, alpha=1.0)
        spec.fit(X, e41)
        preds = spec.predict(X)
        assert len(preds) == 50
        assert not np.isnan(preds).any()

def test_fit_beta():
    spec = ContactResidualSpecialist()
    c = np.array([1.0, 2.0, 3.0])
    e = np.array([0.5, 1.0, 1.5]) # true beta = 0.5

    b_clamped = spec.fit_beta(c, e, beta_bounds=(-0.25, 0.25))
    assert np.isclose(b_clamped, 0.25)

    b_wide = spec.fit_beta(c, e, beta_bounds=(-1.0, 1.0))
    assert np.isclose(b_wide, 0.50)
