"""
Unit tests for Stage 47 modules.
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage47.features import (
    extract_base_channels,
    add_physical_interactions,
    ScaleInvariantRepresentationTransformer,
    ComplexCenteredTransformer,
)
from src.models.stage47.specialist import ContactMechanismSpecialist
from src.models.stage47.domain_robust import DomainRobustSupport
from src.models.stage47.nested_calibration import (
    NestedBetaCalibrator,
    orthogonal_residualize,
    fit_analytical_beta
)

def test_feature_channels_and_interactions():
    df_dummy = pd.DataFrame({
        "total_contacts": [10.0, 20.0, 5.0],
        "contacts_CN": [2.0, 4.0, 1.0],
        "contacts_NO": [1.0, 2.0, 0.5],
        "contacts_OO": [3.0, 6.0, 1.5],
        "contacts_NP": [1.0, 2.0, 0.5],
        "delta_interface_contacts": [-1.0, 2.0, 0.0]
    })
    X_base, names = extract_base_channels(df_dummy, normalized=True)
    assert X_base.shape == (3, 4)
    assert names == ["A_CN", "B_ON", "C_NP", "D_SC"]

    X_inter, inter_names = add_physical_interactions(X_base)
    assert X_inter.shape == (3, 11)  # 4 base + 5 interactions + 2 quadratic
    assert "CN_x_ON" in inter_names
    assert "CN_sq" in inter_names

def test_scale_invariant_and_complex_centering():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    cids = np.array(["C1", "C1", "C2"])

    # R2 log1p transformer
    r2_t = ScaleInvariantRepresentationTransformer(mode="R2").fit(X)
    X_r2 = r2_t.transform(X)
    assert X_r2.shape == X.shape
    assert np.allclose(np.mean(X_r2, axis=0), 0.0)

    # Complex centered
    cc_t = ComplexCenteredTransformer().fit(X, cids)
    X_cc = cc_t.transform(X, cids)
    assert X_cc.shape == X.shape
    # For complex C1: first two samples
    assert np.allclose(np.mean(X_cc[:2], axis=0), 0.0)

def test_nested_calibrator():
    rng = np.random.RandomState(42)
    c = rng.randn(100)
    e = 0.5 * c + rng.randn(100) * 0.1
    cids = np.repeat([f"C{i}" for i in range(20)], 5)

    calib = NestedBetaCalibrator(shrinkage_schedule=[1.0, 0.75, 0.50, 0.25]).fit(c, e, cids)
    assert calib.best_gamma_ in [1.0, 0.75, 0.50, 0.25]
    pred = calib.apply_calibration(c)
    assert len(pred) == len(c)

def test_domain_robust_and_specialists():
    rng = np.random.RandomState(42)
    X = rng.randn(50, 4)
    y = 0.3 * X[:, 0] - 0.2 * X[:, 1] + rng.randn(50) * 0.05

    dom = DomainRobustSupport(k_neighbors=5).fit(X)
    gate = dom.compute_gate(X, gate_type="exponential")
    assert np.all(gate >= 0.0) and np.all(gate <= 1.0)

    spec = ContactMechanismSpecialist(model_type="interaction_ridge", alpha=10.0).fit(X, y)
    p = spec.predict(X)
    assert len(p) == len(y)
