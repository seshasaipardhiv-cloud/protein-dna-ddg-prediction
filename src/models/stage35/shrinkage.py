"""
Stage 35: Shrinkage & Bounding Prior
====================================
Implements Bayesian-inspired shrinkage of the residual correction coefficient
towards zero, and observation-level clipping to prevent extreme corrections.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np


def apply_alpha_shrinkage(
    alpha: float,
    shrinkage_factor: float = 0.5,
    max_alpha: float = 0.20,
) -> float:
    """
    Applies shrinkage towards 0.0:
        alpha_eff = sign(alpha) * min(|alpha| * shrinkage_factor, max_alpha)
    """
    sign = np.sign(alpha)
    mag = abs(alpha) * shrinkage_factor
    clipped_mag = min(mag, max_alpha)
    return float(sign * clipped_mag)


def clip_residual_correction(
    correction: np.ndarray,
    max_abs_correction: float = 1.0,
) -> np.ndarray:
    """
    Clips individual residual corrections to [-max_abs_correction, +max_abs_correction] kcal/mol.
    """
    corr_arr = np.asarray(correction, dtype=np.float64)
    return np.clip(corr_arr, -max_abs_correction, max_abs_correction)
