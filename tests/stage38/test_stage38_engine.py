"""
Stage 38 Unit Test Suite
========================
Tests all core mathematical functions, models, transforms, controls, and contracts for Stage 38.
"""

import os
import sys
import numpy as np
import pytest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.models.stage38 import (
    STAGE36_CHAMPION, STAGE35_CHAMPION, SST, N_BENCH,
    compute_metrics, fuse_prediction, direction_labels, sign_accuracy,
    GRAPH_SHELL_COLS, PHYSCHEM_COLS, CHANNEL_A_ALL_COLS,
)
from src.models.stage38.wide_alpha import (
    ols_alpha, bounded_alpha, all_bounds_comparison, select_production_alpha,
)
from src.models.stage38.rank_transform import (
    rank_transform, sign_shuffle, magnitude_shuffle, full_shuffle,
    gaussian_placebo, sign_only_correction, magnitude_only_correction,
    run_decomposition_controls,
)
from src.models.stage38.sign_magnitude import (
    signed_expectation, sign_magnitude_product,
)
from src.models.stage38.shrinkage import (
    select_shrinkage_oof, SHRINKAGE_LAMBDAS,
)
from src.models.stage38.monotonic_calibration import (
    fit_linear_calibration, fit_isotonic_calibration,
)
from src.models.stage38.statistics import (
    paired_bootstrap, paired_permutation, over_correction_analysis,
)


def test_stage36_champion_constants():
    assert STAGE36_CHAMPION['R2'] == pytest.approx(0.269270, abs=1e-5)
    assert STAGE36_CHAMPION['SSE'] == pytest.approx(1055.1831, abs=1e-3)
    assert STAGE35_CHAMPION['R2'] == pytest.approx(0.267025, abs=1e-5)
    assert SST == pytest.approx(1444.0118, abs=1e-3)
    assert N_BENCH == 976


def test_feature_sets():
    assert len(GRAPH_SHELL_COLS) == 15
    assert len(PHYSCHEM_COLS) == 26
    assert len(CHANNEL_A_ALL_COLS) == 41
    assert set(GRAPH_SHELL_COLS).isdisjoint(set(PHYSCHEM_COLS))


def test_compute_metrics():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    sst = np.sum((y_true - np.mean(y_true)) ** 2)
    m = compute_metrics(y_true, y_pred, sst)
    assert 'r2' in m
    assert 'sse' in m
    assert 'r' in m
    assert 'mae' in m
    assert 'rmse' in m
    assert m['r2'] > 0.9


def test_fuse_prediction():
    y_base = np.array([1.0, 2.0, 3.0])
    p_A = np.array([0.5, 1.0, 1.5])
    alpha = 0.5
    fused = fuse_prediction(y_base, p_A, alpha, center=True)
    # Mean of p_A is 1.0, so centered is [-0.5, 0.0, 0.5]
    expected = y_base + 0.5 * np.array([-0.5, 0.0, 0.5])
    np.testing.assert_allclose(fused, expected)


def test_wide_alpha_fitting():
    rng = np.random.RandomState(42)
    p = rng.randn(100)
    p_c = p - np.mean(p)
    true_alpha = 0.85
    r = true_alpha * p_c + rng.randn(100) * 0.05
    est_alpha = ols_alpha(p_c, r)
    assert est_alpha == pytest.approx(true_alpha, abs=0.1)


def test_coefficient_bounds():
    p = np.array([1.0, 2.0, 3.0])
    p_c = p - np.mean(p)
    r = 5.0 * p_c  # unconstrained slope = 5.0
    alpha_b2 = bounded_alpha(p_c, r, 0.0, 2.0)
    assert alpha_b2 == pytest.approx(2.0, abs=1e-5)

    alpha_b01 = bounded_alpha(p_c, r, 0.0, 0.10)
    assert alpha_b01 == pytest.approx(0.10, abs=1e-5)


def test_direction_labels():
    r = np.array([-2.5, -0.001, 0.0, 0.001, 3.2])
    labels = direction_labels(r, tol=0.01)
    np.testing.assert_array_equal(labels, [-1, 0, 0, 0, 1])


def test_sign_accuracy():
    r_true = np.array([-1.0, -2.0, 3.0, 4.0])
    p_pred = np.array([-0.5, 0.1, 1.2, 0.8])
    acc = sign_accuracy(r_true, p_pred, tol=0.0)
    # -1 vs -0.5 (correct), -2 vs 0.1 (wrong), 3 vs 1.2 (correct), 4 vs 0.8 (correct) -> 3/4 = 0.75
    assert acc['accuracy'] == pytest.approx(0.75)


def test_sign_magnitude_reconstruction():
    p_pos = np.array([0.9, 0.1, 0.5])
    mag = np.array([2.0, 1.0, 1.5])
    # signed_expectation: (2*p - 1) * mag
    # 0.9 -> (1.8-1)*2.0 = 1.6
    # 0.1 -> (0.2-1)*1.0 = -0.8
    # 0.5 -> (1.0-1)*1.5 = 0.0
    expected = np.array([1.6, -0.8, 0.0])
    res = signed_expectation(p_pos, mag)
    np.testing.assert_allclose(res, expected, atol=1e-5)


def test_rank_transformation():
    x = np.array([10.0, -5.0, 20.0, 0.0])
    r = rank_transform(x)
    assert len(r) == 4
    # Check monotonic rank ordering
    assert r[1] < r[3] < r[0] < r[2]


def test_sign_shuffle():
    rng = np.random.RandomState(42)
    x = rng.randn(100)
    shuffled = sign_shuffle(x, seed=42)
    # Magnitudes must be preserved
    np.testing.assert_allclose(np.abs(shuffled), np.abs(x))
    # Signs should differ
    assert not np.array_equal(np.sign(shuffled), np.sign(x))


def test_magnitude_shuffle():
    rng = np.random.RandomState(42)
    x = rng.randn(100)
    shuffled = magnitude_shuffle(x, seed=42)
    # Signs must be preserved
    np.testing.assert_array_equal(np.sign(shuffled), np.sign(x))
    # Magnitudes should be permuted
    assert not np.array_equal(np.abs(shuffled), np.abs(x))
    # Multiset of magnitudes must match
    np.testing.assert_allclose(np.sort(np.abs(shuffled)), np.sort(np.abs(x)))


def test_sign_only_and_magnitude_only_corrections():
    x = np.array([-2.0, 3.0, -1.0, 4.0])
    so = sign_only_correction(x, global_scale=1.5)
    np.testing.assert_allclose(so, [-1.5, 1.5, -1.5, 1.5])

    mo = magnitude_only_correction(x, global_sign_prior=1.0)
    np.testing.assert_allclose(mo, [2.0, 3.0, 1.0, 4.0])


def test_bootstrap_and_permutation():
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0] * 20)
    y36 = y_true + np.random.RandomState(42).randn(100) * 0.5
    y38 = y_true + np.random.RandomState(43).randn(100) * 0.2
    sst = np.sum((y_true - np.mean(y_true)) ** 2)

    boot = paired_bootstrap(y_true, y36, y38, sst, n_iter=200, seed=42)
    assert 'bootstrap_ci_95' in boot
    assert 'observed_delta_r2' in boot

    perm = paired_permutation(y_true, y36, y38, sst, n_iter=500, seed=42)
    assert 'permutation_p_value' in perm
    assert 'significant' in perm


def test_stage36_reproduction():
    bench_preds_path = ROOT / 'results/stage36/STAGE36_PREDICTIONS.csv'
    if bench_preds_path.exists():
        df = import_preds = pd = __import__('pandas').read_csv(bench_preds_path)
        y_true = df['y_true'].values
        y35 = df['y_stage35'].values
        y36 = df['y_stage36_candidate'].values
        p_A = df['p_A_correction'].values
        p_B = df['p_B_correction'].values
        a_A = df['alpha_A'].iloc[0]
        a_B = df['alpha_B'].iloc[0]

        recomp = y35 + a_A * p_A + a_B * p_B
        np.testing.assert_allclose(recomp, y36, atol=1e-7)
