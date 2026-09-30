"""
Unit Tests for Stage 42 Model Architecture, Metrics, and Promotion Engine
"""

import pytest
import numpy as np
import pandas as pd

from src.models.stage42 import compute_metrics, CHAMPION_R2, CHAMPION_SSE
from src.models.stage42.paper_model import create_paper_model
from src.models.stage42.residual_stack import fit_bounded_residual_beta, apply_residual_stack
from src.models.stage42.statistics import evaluate_two_gate_promotion


def test_compute_metrics():
    """Verify compute_metrics calculates Capital R² and Pearson r strictly."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.1, 1.9, 3.1, 3.9, 5.1])
    
    m = compute_metrics(y_true, y_pred, sst=10.0)
    assert m['SSE'] > 0
    assert m['capital_R2'] > 0.95
    assert m['Pearson_r'] > 0.99
    assert m['MAE'] > 0


def test_model_instantiation():
    """Verify all 4 paper model families instantiate and fit dummy data."""
    X = pd.DataFrame(np.random.randn(20, 10))
    y = np.random.randn(20)

    for m_type in ['linear', 'ridge', 'xgboost', 'rf']:
        m = create_paper_model(m_type)
        m.fit(X, y)
        preds = m.predict(X)
        assert len(preds) == 20
        assert not np.isnan(preds).any()


def test_bounded_residual_beta():
    """Verify residual beta is strictly bounded within [-max_beta, max_beta]."""
    y_true = np.random.randn(50)
    y_base = y_true + np.random.randn(50) * 0.5
    y_paper = y_true + np.random.randn(50) * 0.2
    groups = np.repeat(np.arange(5), 10)

    mean_beta, fold_betas, stats = fit_bounded_residual_beta(
        y_true, y_base, y_paper, groups, max_beta=0.10, n_splits=5
    )
    assert -0.10 <= mean_beta <= 0.10
    for b in fold_betas:
        assert -0.10 <= b <= 0.10


def test_two_gate_promotion_logic():
    """Verify Two-Gate decision handles both passing and failing cases."""
    # Case 1: Passes Gate A, Fails Gate B (R² < champion)
    dec_fail = evaluate_two_gate_promotion(
        paper_r=0.69, paper_mae=0.73,
        bench_r2=0.275, bench_sse=1046.0,
        ci_positive=False, p_value=0.15,
        champion_r2=CHAMPION_R2, champion_sse=CHAMPION_SSE
    )
    assert dec_fail['gate_a_paper_parity']['status'] is True
    assert dec_fail['gate_b_benchmark']['status'] is False
    assert dec_fail['verdict'] == "RETAIN_STAGE41"
    assert dec_fail['champion'] == "Stage 41"

    # Case 2: Passes Both Gates
    dec_pass = evaluate_two_gate_promotion(
        paper_r=0.69, paper_mae=0.73,
        bench_r2=0.285, bench_sse=1030.0,
        ci_positive=True, p_value=0.001,
        champion_r2=CHAMPION_R2, champion_sse=CHAMPION_SSE
    )
    assert dec_pass['gate_a_paper_parity']['status'] is True
    assert dec_pass['gate_b_benchmark']['status'] is True
    assert dec_pass['verdict'] == "PROMOTE_STAGE42"
    assert dec_pass['champion'] == "Stage 42"
