"""
Stage 23: Negative Controls
===========================
Generates negative controls to verify physical alignment:
  1. Random matched correction (matches mean, std, range)
  2. Shuffled correction (breaks mutation-specific pairing)
  3. Permuted pairwise signal (shuffled input p)
  4. Random monotonic control (monotonic fit on permuted targets)
"""

import numpy as np

def generate_random_correction(
    correction: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Generates synthetic random correction matched in mean, variance, and range.
    """
    rng = np.random.RandomState(seed)
    corr = np.asarray(correction, dtype=np.float32)
    mu = float(np.mean(corr))
    sigma = float(np.std(corr))
    c_min = float(np.min(corr))
    c_max = float(np.max(corr))

    rand_corr = rng.normal(loc=mu, scale=max(sigma, 1e-6), size=len(corr)).astype(np.float32)
    rand_corr = np.clip(rand_corr, c_min, c_max)
    return rand_corr

def generate_shuffled_correction(
    correction: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Decouples the correction from the mutation identity via random permutation.
    """
    rng = np.random.RandomState(seed)
    corr = np.asarray(correction, dtype=np.float32).copy()
    rng.shuffle(corr)
    return corr

def generate_permuted_pairwise(
    p: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Permutes the input pairwise signal vector p.
    """
    rng = np.random.RandomState(seed)
    p_perm = np.asarray(p, dtype=np.float32).copy()
    rng.shuffle(p_perm)
    return p_perm

def generate_random_monotonic_control(
    p: np.ndarray,
    r: np.ndarray,
    seed: int = 42
) -> np.ndarray:
    """
    Fits a monotonic curve to permuted residuals r to verify if spurious monotonicity yields gain.
    """
    from .calibration_engine import MonotonicSplineCalibrator
    rng = np.random.RandomState(seed)
    r_shuff = np.asarray(r, dtype=np.float32).copy()
    rng.shuffle(r_shuff)
    calib = MonotonicSplineCalibrator()
    calib.fit(p, r_shuff)
    return calib.predict(p)
