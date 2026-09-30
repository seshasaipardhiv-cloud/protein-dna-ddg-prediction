"""
Stage 40 Engine Unit Tests
==========================
Verifies core mathematical routines, monotonicity guarantees, conservative amplitude estimation,
reliability gating, complex-aware domain support, inference, and statistical routines.
"""

import sys
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage40 import (
    STAGE36_CHAMPION,
    STAGE35_CHAMPION,
    SST,
    N_BENCH,
    compute_metrics,
)
from src.models.stage40.confidence_amplitude import (
    compute_sign_confidence,
    ConfidenceAmplitudeModel,
)
from src.models.stage40.monotonic_calibration import (
    MonotonicPiecewiseConstant,
    MonotonicPiecewiseLinear,
    MonotonicIsotonicCurve,
)
from src.models.stage40.reliability_gate import (
    TargetFreeReliabilityModel,
    ReliabilityGate,
)
from src.models.stage40.domain_support import DomainSupportModel
from src.models.stage40.inference import predict_stage40, evaluate_stage40_promotion
from src.models.stage40.statistics import (
    paired_bootstrap,
    paired_permutation,
    complex_level_bootstrap,
)


def test_stage36_champion_values():
    assert STAGE36_CHAMPION['R2'] == pytest.approx(0.269270, abs=1e-5)
    assert STAGE36_CHAMPION['SSE'] == pytest.approx(1055.1831, abs=1e-3)
    assert SST == pytest.approx(1444.0118, abs=1e-3)
    assert N_BENCH == 976


def test_confidence_computation():
    p = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    c = compute_sign_confidence(p)
    np.testing.assert_allclose(c, [1.0, 0.5, 0.0, 0.5, 1.0])
    assert np.all((c >= 0.0) & (c <= 1.0))


def test_monotonic_piecewise_constant():
    c = np.linspace(0.0, 1.0, 100)
    # Noisy data where unconstrained fit might fluctuate
    rng = np.random.RandomState(42)
    y_amp = 0.5 + 0.3 * c + rng.randn(100) * 0.2

    for est in ['median', 'trimmed_mean', 'lower_quantile', 'mean']:
        mpc = MonotonicPiecewiseConstant(n_bins=5).fit(c, y_amp, estimator=est)
        preds = mpc.predict(np.linspace(0.0, 1.0, 50))
        # Strictly non-decreasing
        assert np.all(np.diff(preds) >= -1e-12)


def test_monotonic_piecewise_linear():
    c = np.linspace(0.0, 1.0, 100)
    y_amp = 0.4 + 0.6 * (c ** 2)
    mpl = MonotonicPiecewiseLinear(n_anchors=5).fit(c, y_amp)
    preds = mpl.predict(np.linspace(0.0, 1.0, 50))
    assert np.all(np.diff(preds) >= -1e-12)


def test_monotonic_isotonic_curve():
    c = np.linspace(0.0, 1.0, 100)
    y_amp = 0.3 + 0.5 * c
    iso = MonotonicIsotonicCurve().fit(c, y_amp)
    preds = iso.predict(np.linspace(0.0, 1.0, 50))
    assert np.all(np.diff(preds) >= -1e-12)


def test_confidence_amplitude_estimators():
    rng = np.random.RandomState(42)
    c = rng.uniform(0.0, 1.0, 200)
    r36 = rng.randn(200) * (0.5 + 0.5 * c)

    for est in ['median', 'trimmed_mean', 'lower_quantile', 'shrinkage', 'isotonic']:
        cam = ConfidenceAmplitudeModel(estimator=est, n_bins=5).fit(c, r36)
        preds = cam.predict(np.array([0.1, 0.5, 0.9]))
        assert len(preds) == 3
        assert np.all(preds >= 0.0)
        # Check monotonic non-decreasing
        assert preds[0] <= preds[1] <= preds[2] + 1e-6


def test_target_free_reliability_and_gates():
    rng = np.random.RandomState(42)
    X_train = rng.randn(100, 4)
    rel_model = TargetFreeReliabilityModel(k_neighbors=5).fit(X_train)

    p_pos = np.array([0.9, 0.5, 0.1])
    X_test = rng.randn(3, 4)
    R = rel_model.compute_reliability(p_pos, X_test)
    assert len(R) == 3
    assert np.all((R >= 0.0) & (R <= 1.0))

    # Test all 5 gating modes
    for mode in ['none', 'linear', 'sqrt', 'threshold', 'soft_floor']:
        gate = ReliabilityGate(mode=mode, tau=0.1, rho=0.1)
        G = gate.compute_gate(R)
        assert len(G) == 3
        assert np.all(G >= 0.0)
        if mode == 'none':
            assert np.allclose(G, 1.0)
        elif mode == 'linear':
            assert np.allclose(G, R)
        elif mode == 'sqrt':
            assert np.allclose(G, np.sqrt(R))


def test_domain_support():
    rng = np.random.RandomState(42)
    X_train = rng.randn(100, 4)
    complex_ids = np.repeat([f'c{i}' for i in range(10)], 10)

    dsm = DomainSupportModel(n_complex_neighbors=3).fit(X_train, complex_ids)

    # In-distribution point
    X_in = rng.randn(5, 4) * 0.5
    D_in = dsm.compute_domain_support(X_in)

    # Extreme OOD point
    X_out = rng.randn(5, 4) * 10.0
    D_out = dsm.compute_domain_support(X_out)

    assert np.all((D_in >= 0.05) & (D_in <= 1.0))
    assert np.all((D_out >= 0.05) & (D_out <= 1.0))
    # Domain support must be strictly higher for in-distribution points than extreme OOD points
    assert np.mean(D_in) > np.mean(D_out)


def test_predict_stage40_and_cap():
    y36 = np.array([0.0, 1.0, 2.0])
    p_pos = np.array([0.9, 0.1, 0.5])
    m_amp = np.array([1.0, 1.0, 1.0])
    gate = np.array([0.5, 0.5, 0.5])
    dom = np.array([0.8, 0.8, 0.8])

    y40, corr = predict_stage40(y36, p_pos, m_amp, gate, dom, cap_value=0.2)
    assert np.all(np.abs(corr) <= 0.2 + 1e-8)
    np.testing.assert_allclose(y40, y36 + corr)


def test_statistical_validation_modules():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 10)
    y36 = y_true + np.random.RandomState(42).randn(50) * 0.3
    y40 = y_true + np.random.RandomState(43).randn(50) * 0.3

    boot = paired_bootstrap(y_true, y36, y40, sst=100.0, n_iter=100, seed=42)
    assert 'ci95_delta_r2' in boot
    assert 'improved_fraction' in boot

    perm = paired_permutation(y_true, y36, y40, n_iter=200, seed=42)
    assert 'permutation_p_value' in perm
