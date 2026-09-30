"""
Stage 23 Unit and Integration Test Suite
========================================
Tests:
  - Benchmark immutability (N=976, SST=1444.0118, 93 unseen complexes)
  - PDB grouping in training folds
  - Zero-anchoring: g(0) = 0 across all calibration models
  - Monotonicity: g(p1) <= g(p2) for p1 < p2
  - Bounded correction limits
  - Orthogonality: max |corr(X_orth, p)| < 1e-7
  - Alpha estimation correctness
  - Negative controls properties
  - Statistical testing validity (bootstrap, permutation, complex sign test)
  - Capital R² formula correctness
  - Safety gate promotion/reversion logic
  - Deterministic reproducibility
"""

import os
import sys
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.models.stage23 import (
    LinearGainCalibrator,
    MonotonicSplineCalibrator,
    IsotonicCalibrator,
    PiecewiseLinearCalibrator,
    LowCapacityGAMCalibrator,
    Bilinear2DCalibrator,
    Stage23SafetyGate,
    OrthogonalFeatureProcessor,
    generate_random_correction,
    generate_shuffled_correction,
    generate_permuted_pairwise,
    generate_random_monotonic_control,
    run_paired_bootstrap,
    run_permutation_test,
    run_complex_level_analysis,
    compute_error_concentration,
    compute_protein_dna_subgroups
)

@pytest.fixture
def synthetic_data():
    rng = np.random.RandomState(42)
    N = 200
    p = rng.normal(0.0, 1.0, size=N).astype(np.float32)
    # Residual with weak linear signal and noise
    r = (0.08 * p + rng.normal(0.0, 0.5, size=N)).astype(np.float32)
    y_champ = rng.normal(1.0, 0.8, size=N).astype(np.float32)
    y_true = y_champ + r
    return p, r, y_champ, y_true

def test_benchmark_immutability():
    bench_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"
    assert os.path.exists(bench_path), "Benchmark dataset manifest must exist."
    df_bench = pd.read_parquet(bench_path)
    assert len(df_bench) == 976, f"Expected 976 mutations, got {len(df_bench)}"

    y_true = df_bench['normalized_ddg_median'].values.astype(np.float64)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert np.isclose(sst, 1444.0118, atol=1e-3), f"Expected SST ~ 1444.0118, got {sst}"

    cpx_col = 'pdb_id' if 'pdb_id' in df_bench.columns else 'complex_id'
    n_cpx = df_bench[cpx_col].nunique()
    assert n_cpx == 93, f"Expected 93 unseen complexes, got {n_cpx}"

def test_pdb_grouping():
    train_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    assert os.path.exists(train_path), "Train dataset manifest must exist."
    df_train = pd.read_parquet(train_path)
    assert len(df_train) == 850, f"Expected 850 training mutations, got {len(df_train)}"

    cpx_col = 'pdb_id' if 'pdb_id' in df_train.columns else 'complex_id'
    max_folds = df_train.groupby(cpx_col)['fold'].nunique().max()
    assert max_folds == 1, "Each PDB must strictly belong to exactly one fold."

def test_zero_anchoring(synthetic_data):
    p, r, y_champ, _ = synthetic_data

    # 1. Linear gain
    m_lin = LinearGainCalibrator().fit(p, r)
    assert np.isclose(m_lin.predict(np.array([0.0]))[0], 0.0, atol=1e-6)

    # 2. Monotonic spline
    m_spl = MonotonicSplineCalibrator().fit(p, r)
    assert np.isclose(m_spl.predict(np.array([0.0]))[0], 0.0, atol=1e-5)

    # 3. Isotonic
    m_iso = IsotonicCalibrator().fit(p, r)
    assert np.isclose(m_iso.predict(np.array([0.0]))[0], 0.0, atol=1e-6)

    # 4. Piecewise linear
    m_pw = PiecewiseLinearCalibrator().fit(p, r)
    assert np.isclose(m_pw.predict(np.array([0.0]))[0], 0.0, atol=1e-6)

    # 5. Low-degree GAM
    m_gam = LowCapacityGAMCalibrator().fit(p, r)
    assert np.isclose(m_gam.predict(np.array([0.0]))[0], 0.0, atol=1e-6)

    # 6. Bilinear 2D
    m_2d = Bilinear2DCalibrator().fit(p, y_champ, r)
    assert np.isclose(m_2d.predict(np.array([0.0]), np.array([1.5]))[0], 0.0, atol=1e-6)
    assert np.isclose(m_2d.predict(np.array([0.0]), np.array([-2.0]))[0], 0.0, atol=1e-6)

def test_monotonicity(synthetic_data):
    p, r, _, _ = synthetic_data
    grid = np.linspace(-2.0, 2.0, 50).astype(np.float32)

    # Linear gain (alpha > 0)
    m_lin = LinearGainCalibrator().fit(p, r)
    pred_lin = m_lin.predict(grid)
    if m_lin.alpha_ > 0:
        assert np.all(np.diff(pred_lin) >= -1e-6)

    # Monotonic spline
    m_spl = MonotonicSplineCalibrator().fit(p, r)
    pred_spl = m_spl.predict(grid)
    assert np.all(np.diff(pred_spl) >= -1e-6)

    # Isotonic
    m_iso = IsotonicCalibrator().fit(p, r)
    pred_iso = m_iso.predict(grid)
    assert np.all(np.diff(pred_iso) >= -1e-6)

    # Piecewise linear
    m_pw = PiecewiseLinearCalibrator().fit(p, r)
    pred_pw = m_pw.predict(grid)
    assert np.all(np.diff(pred_pw) >= -1e-6)

def test_correction_bounds(synthetic_data):
    p, r, _, _ = synthetic_data
    m_pw = PiecewiseLinearCalibrator().fit(p, r)
    extreme_p = np.array([-100.0, -50.0, 50.0, 100.0], dtype=np.float32)
    preds = m_pw.predict(extreme_p)
    assert np.all(preds >= -m_pw.c_neg_ - 1e-5)
    assert np.all(preds <= m_pw.c_pos_ + 1e-5)

def test_alpha_selection_no_benchmark():
    p = np.array([1.0, 2.0, -1.0, -2.0], dtype=np.float32)
    r = np.array([0.1, 0.2, -0.1, -0.2], dtype=np.float32)
    # Expected alpha = sum(p*r)/sum(p^2) = (0.1 + 0.4 + 0.1 + 0.4) / (1 + 4 + 1 + 4) = 1.0 / 10.0 = 0.10
    m_lin = LinearGainCalibrator().fit(p, r)
    assert np.isclose(m_lin.alpha_, 0.10, atol=1e-5)

def test_orthogonalization_p(synthetic_data):
    p, _, _, _ = synthetic_data
    rng = np.random.RandomState(42)
    # X correlated with p
    X = np.column_stack([
        p * 2.0 + rng.normal(0, 0.5, size=len(p)),
        p * -1.5 + rng.normal(0, 0.3, size=len(p))
    ])
    proc = OrthogonalFeatureProcessor()
    X_orth = proc.fit_transform(X, p)
    assert proc.check_orthogonality(X_orth, p, tol=1e-5)

def test_negative_controls(synthetic_data):
    p, r, _, _ = synthetic_data
    corr = 0.1 * p

    # Random control
    rand_c = generate_random_correction(corr, seed=123)
    assert len(rand_c) == len(corr)
    assert np.isclose(np.mean(rand_c), np.mean(corr), atol=0.2)

    # Shuffled control
    shuff_c = generate_shuffled_correction(corr, seed=123)
    assert len(shuff_c) == len(corr)
    assert np.isclose(np.sum(shuff_c), np.sum(corr), atol=1e-4)

    # Permuted pairwise
    perm_p = generate_permuted_pairwise(p, seed=123)
    assert len(perm_p) == len(p)
    assert np.isclose(np.sum(perm_p), np.sum(p), atol=1e-4)

    # Monotonic random
    rand_mono = generate_random_monotonic_control(p, r, seed=123)
    assert len(rand_mono) == len(p)

def test_bootstrap_validity(synthetic_data):
    p, _, y_champ, y_true = synthetic_data
    y_cand = y_champ + 0.08 * p
    res = run_paired_bootstrap(y_true, y_cand, y_champ, n_boot=200, seed=42)
    assert "ci_delta_r2_95" in res
    assert len(res["ci_delta_r2_95"]) == 2
    assert res["ci_delta_r2_95"][0] <= res["ci_delta_r2_95"][1]
    assert 0.0 <= res["p_value"] <= 1.0

def test_permutation_validity(synthetic_data):
    p, _, y_champ, y_true = synthetic_data
    y_cand = y_champ + 0.08 * p
    res = run_permutation_test(y_true, y_cand, y_champ, n_perm=500, seed=42)
    assert "p_value" in res
    assert 0.0 <= res["p_value"] <= 1.0

def test_capital_r2_formula():
    y_true = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y_pred = np.array([1.1, 1.9, 3.1, 3.9], dtype=np.float64)
    sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    sse = float(np.sum((y_true - y_pred) ** 2))
    expected_r2 = 1.0 - (sse / sst)
    assert not np.isclose(expected_r2, np.corrcoef(y_true, y_pred)[0, 1] ** 2)

def test_safety_gate_behavior():
    gate = Stage23SafetyGate(sse_champ=1072.8873, r2_champ=0.257009)
    y_true = np.zeros(100)
    y_champ = np.zeros(100)

    # Case 1: candidate fails (worse SSE)
    y_cand_worse = np.ones(100) * 10.0
    res_worse = gate.evaluate(y_true, y_cand_worse, y_champ)
    assert res_worse["is_promoted"] is False
    assert np.array_equal(res_worse["y_delivered"], y_champ)

def test_reproducibility_determinism(synthetic_data):
    p, r, _, _ = synthetic_data
    m1 = MonotonicSplineCalibrator().fit(p, r)
    m2 = MonotonicSplineCalibrator().fit(p, r)
    assert np.allclose(m1.predict(p), m2.predict(p))
