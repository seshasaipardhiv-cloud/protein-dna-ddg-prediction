"""
Stage 39 Unit Tests
===================
Tests core modules, probability calibration, conditional magnitude binning,
target-free reliability, signed expectation reconstruction, and contracts.
"""

import sys
import numpy as np
import pytest
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage39 import (
    STAGE36_CHAMPION, STAGE35_CHAMPION, SST, N_BENCH, SEEDS,
    compute_metrics, PRIMARY_FEATURE_COLS,
)
from src.models.stage39.direction_calibrator import (
    DirectionCalibrator, evaluate_direction_metrics, compute_expected_calibration_error,
)
from src.models.stage39.magnitude_calibrator import (
    GlobalMeanMagnitude, IsotonicMagnitudeCalibrator, HuberMagnitudeRegressor,
    evaluate_magnitude_metrics,
)
from src.models.stage39.conditional_bins import ConditionalMagnitudeBins
from src.models.stage39.quantile_calibration import QuantileMagnitudeModel
from src.models.stage39.reliability import TargetFreeReliabilityModel
from src.models.stage39.signed_expectation import (
    compute_signed_expectation, sign_only_correction, magnitude_only_correction,
    shuffle_sign_control, shuffle_magnitude_control,
)
from src.models.stage39.correction_cap import TrainingDerivedCap
from src.models.stage39.inference import predict_stage39, evaluate_stage39_promotion
from src.models.stage39.statistics import paired_bootstrap, paired_permutation
from src.models.stage39.uncertainty import evaluate_error_concentration, evaluate_overcorrection


def test_stage36_champion_constants():
    assert STAGE36_CHAMPION['R2'] == pytest.approx(0.269270, abs=1e-5)
    assert STAGE36_CHAMPION['SSE'] == pytest.approx(1055.1831, abs=1e-3)
    assert SST == pytest.approx(1444.0118, abs=1e-3)
    assert N_BENCH == 976
    assert SEEDS == [11, 22, 33, 44, 55]


def test_direction_calibrator_platt():
    rng = np.random.RandomState(42)
    X = rng.randn(100, 5)
    # Binary target aligned with X[:, 0]
    r36 = X[:, 0] + rng.randn(100) * 0.2

    cal = DirectionCalibrator(base_model_type='logistic', calibration_method='platt', random_state=42)
    cal.fit(X[:80], r36[:80], X[80:], r36[80:])
    probs = cal.predict_proba_pos(X[80:])

    assert len(probs) == 20
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    ece = compute_expected_calibration_error((r36[80:] > 0).astype(int), probs)
    assert 0.0 <= ece <= 1.0


def test_magnitude_calibrator():
    abs_s_A = np.array([0.1, 0.5, 1.0, 1.5, 2.0, 3.0])
    r36 = np.array([0.2, -0.4, 0.9, -1.3, 1.8, -2.9])

    # Global mean
    gmm = GlobalMeanMagnitude().fit(abs_s_A, r36)
    preds_gmm = gmm.predict(abs_s_A)
    assert np.allclose(preds_gmm, np.mean(np.abs(r36)))

    # Isotonic
    iso = IsotonicMagnitudeCalibrator().fit(abs_s_A, r36)
    preds_iso = iso.predict(abs_s_A)
    # Monotonicity check
    assert np.all(np.diff(preds_iso) >= 0.0)


def test_conditional_bins():
    rng = np.random.RandomState(42)
    abs_s = np.linspace(0.1, 3.0, 100)
    r = abs_s * 0.8 + rng.randn(100) * 0.1

    cb = ConditionalMagnitudeBins(n_bins=5).fit(abs_s, r)
    pred_m = cb.predict(np.array([0.2, 1.5, 2.8]))
    assert len(pred_m) == 3
    # Check monotonically higher expected magnitude for higher bins
    assert pred_m[0] < pred_m[1] < pred_m[2]


def test_quantile_calibration():
    rng = np.random.RandomState(42)
    abs_s = rng.uniform(0.1, 3.0, 100)
    r = abs_s * 0.7 + rng.randn(100) * 0.2

    qm = QuantileMagnitudeModel(quantiles=[0.25, 0.50, 0.75]).fit(abs_s, r)
    q50, iqr = qm.predict_point_and_uncertainty(abs_s[:10])
    assert len(q50) == 10
    assert len(iqr) == 10
    assert np.all(iqr >= 0.0)


def test_target_free_reliability():
    rng = np.random.RandomState(42)
    X_train = rng.randn(100, 4)
    rel_model = TargetFreeReliabilityModel(k_neighbors=5, gate_type='continuous').fit(X_train)

    # In-distribution point
    X_test_in = rng.randn(10, 4) * 0.5
    p_pos_in = np.array([0.9] * 10)  # high confidence
    r_in = rel_model.compute_reliability(p_pos_in, X_test_in)

    # Out-of-distribution point with low confidence
    X_test_out = rng.randn(10, 4) * 5.0
    p_pos_out = np.array([0.5] * 10)  # zero confidence
    r_out = rel_model.compute_reliability(p_pos_out, X_test_out)

    assert np.all((r_in >= 0.0) & (r_in <= 1.0))
    assert np.all((r_out >= 0.0) & (r_out <= 1.0))
    # In-distribution high confidence must have significantly higher reliability than OOD zero confidence
    assert np.mean(r_in) > np.mean(r_out)


def test_signed_expectation_and_controls():
    p_pos = np.array([0.9, 0.1, 0.5])
    m_hat = np.array([2.0, 2.0, 2.0])
    rel = np.array([1.0, 1.0, 1.0])

    # Expected: (2*0.9 - 1)*2 = 1.6, (2*0.1 - 1)*2 = -1.6, (2*0.5 - 1)*2 = 0
    corr = compute_signed_expectation(p_pos, m_hat, rel)
    np.testing.assert_allclose(corr, [1.6, -1.6, 0.0])

    # Random sign shuffle preserves magnitudes
    shuff_s = shuffle_sign_control(p_pos, m_hat, rel, seed=42)
    assert len(shuff_s) == 3


def test_correction_cap():
    r36_tr = np.array([0.5, 1.0, 1.5, 2.0, 5.0])
    cap_model = TrainingDerivedCap(percentile=80.0).fit(r36_tr)

    corr = np.array([-10.0, -1.0, 0.0, 1.0, 10.0])
    bounded = cap_model.apply(corr)
    assert np.max(np.abs(bounded)) <= cap_model.cap_value + 1e-6


def test_predict_stage39():
    y36 = np.array([1.0, 2.0, 3.0])
    p_pos = np.array([0.8, 0.2, 0.5])
    m_hat = np.array([1.0, 1.0, 1.0])
    y39, corr = predict_stage39(y36, p_pos, m_hat, reliability=np.array([1.0, 1.0, 1.0]), cap_value=0.5)

    assert len(y39) == 3
    assert np.all(np.abs(corr) <= 0.5)
    np.testing.assert_allclose(y39, y36 + corr)


def test_statistics_bootstrap_and_permutation():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 10)
    y36 = y_true + np.random.RandomState(42).randn(50) * 0.3
    y39 = y_true + np.random.RandomState(43).randn(50) * 0.3

    boot = paired_bootstrap(y_true, y36, y39, sst=100.0, n_iter=100, seed=42)
    assert 'ci95_delta_r2' in boot

    perm = paired_permutation(y_true, y36, y39, n_iter=200, seed=42)
    assert 'permutation_p_value' in perm


def test_stage36_reproduction_audit():
    import json
    audit_file = ROOT / 'results/stage39/stage39_reproduction_audit.json'
    assert audit_file.exists()
    with open(audit_file, 'r') as f:
        data = json.load(f)
    assert data['reproduction_passed'] is True
    assert data['max_diff'] < 1e-7


def test_leakage_and_benchmark_isolation():
    import json
    leakage_file = ROOT / 'results/stage39/stage39_leakage_audit.json'
    assert leakage_file.exists()
    with open(leakage_file, 'r') as f:
        data = json.load(f)
    assert data['mutation_id_overlap'] == 0
    assert data['leakage_detected'] is False
    assert data['zero_shot_isolation_strictly_preserved'] is True


def test_groupkfold_isolation():
    from sklearn.model_selection import GroupKFold
    complexes = np.array(['c1', 'c1', 'c2', 'c2', 'c3', 'c4', 'c5', 'c5'])
    X = np.ones((8, 2))
    gkf = GroupKFold(n_splits=3)
    for tr, val in gkf.split(X, groups=complexes):
        tr_groups = set(complexes[tr])
        val_groups = set(complexes[val])
        assert len(tr_groups.intersection(val_groups)) == 0


def test_protein_dna_indicator():
    # Verify indicator integrity
    mcsm_bm = pd.read_parquet(ROOT / 'data/stage34/mcsm_features_bench.parquet')
    assert 'is_dna' in mcsm_bm.columns
    is_dna = mcsm_bm['is_dna'].values
    assert set(np.unique(is_dna)).issubset({0, 1, False, True})


def test_reproducibility_audit():
    import json
    rep_file = ROOT / 'results/stage39/stage39_reproducibility.json'
    assert rep_file.exists()
    with open(rep_file, 'r') as f:
        data = json.load(f)
    assert data['deterministic_execution'] is True
    assert data['benchmark_evaluation_count'] == 1

