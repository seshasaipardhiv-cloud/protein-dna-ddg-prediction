"""
Stage 39: Signed Expectation & Combination
==========================================
Combines calibrated sign probability, conditional expected magnitude,
and target-free reliability score:
    correction = R(X) * (2 * p_pos - 1) * m_hat
Also provides controlled ablations and placebo shuffles.
"""

import numpy as np
from typing import Optional


def compute_signed_expectation(
    p_pos: np.ndarray,
    m_hat: np.ndarray,
    reliability: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Computes signed expected correction:
        E[r] = R(X) * (2 * p_pos - 1) * m_hat
    """
    sign_exp = 2.0 * p_pos - 1.0
    r_factor = reliability if reliability is not None else 1.0
    return r_factor * sign_exp * np.abs(m_hat)


def sign_only_correction(
    p_pos: np.ndarray,
    global_mean_magnitude: float,
    reliability: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Sign-only control:
        E[r] = R(X) * (2 * p_pos - 1) * constant_m
    """
    sign_exp = 2.0 * p_pos - 1.0
    r_factor = reliability if reliability is not None else 1.0
    return r_factor * sign_exp * global_mean_magnitude


def magnitude_only_correction(
    m_hat: np.ndarray,
    global_sign_prior: float = 1.0,
    reliability: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Magnitude-only control:
        E[r] = R(X) * global_sign_prior * m_hat
    """
    r_factor = reliability if reliability is not None else 1.0
    return r_factor * np.sign(global_sign_prior) * np.abs(m_hat)


def shuffle_sign_control(
    p_pos: np.ndarray,
    m_hat: np.ndarray,
    reliability: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Critical control: preserve calibrated magnitude and reliability, but randomize signs."""
    rng = np.random.RandomState(seed)
    p_shuffled = rng.permutation(p_pos)
    return compute_signed_expectation(p_shuffled, m_hat, reliability)


def shuffle_magnitude_control(
    p_pos: np.ndarray,
    m_hat: np.ndarray,
    reliability: Optional[np.ndarray] = None,
    seed: int = 42,
) -> np.ndarray:
    """Critical control: preserve calibrated sign probabilities, but randomize magnitudes."""
    rng = np.random.RandomState(seed)
    m_shuffled = rng.permutation(m_hat)
    return compute_signed_expectation(p_pos, m_shuffled, reliability)


def shuffle_reliability_control(
    p_pos: np.ndarray,
    m_hat: np.ndarray,
    reliability: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    """Placebo control: randomize reliability weights."""
    rng = np.random.RandomState(seed)
    r_shuffled = rng.permutation(reliability)
    return compute_signed_expectation(p_pos, m_hat, r_shuffled)
