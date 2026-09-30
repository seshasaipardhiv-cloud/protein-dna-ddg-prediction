"""
Stage 36: Coefficient Shrinkage
===============================
Implements shrinkage for multi-channel residual corrections (Section 4 & 31).
Applies conservative damping to prevent over-correcting on out-of-distribution complexes.
"""

from typing import Tuple
import numpy as np


def apply_two_channel_shrinkage(
    alpha_A: float,
    alpha_B: float,
    shrinkage_factor: float = 0.5,
) -> Tuple[float, float]:
    """
    Applies shrinkage to channel coefficients.
    alpha_shrunk = shrinkage_factor * alpha
    """
    factor = float(np.clip(shrinkage_factor, 0.0, 1.0))
    return float(alpha_A * factor), float(alpha_B * factor)


def compute_empirical_bayes_shrinkage(
    fold_alphas: np.ndarray,
    prior_mean: float = 0.0,
) -> float:
    """
    Computes an empirical Bayes shrinkage factor based on cross-fold variance.
    If cross-fold variance is high relative to the mean, shrinkage toward prior is stronger.
    """
    var = float(np.var(fold_alphas, ddof=1)) if len(fold_alphas) > 1 else 1.0
    mean = float(np.mean(fold_alphas))
    signal_to_noise = (mean - prior_mean) ** 2 / (var + 1e-6)
    shrinkage = signal_to_noise / (signal_to_noise + 1.0)
    return float(np.clip(shrinkage, 0.1, 1.0))
