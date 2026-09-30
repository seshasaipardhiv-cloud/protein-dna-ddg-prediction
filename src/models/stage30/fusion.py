"""
Stage 30: Residual Correction Fusion
====================================
Combines the Stage 26 champion baseline with the transferred
mutation-transformation residual correction:
    y_hat = y_stage26 + α_target * r_target_hat

Zero-shift default: If α_target = 0, y_hat strictly reverts to Stage 26.
"""

from typing import Dict, Tuple
import numpy as np


def fuse_stage26_with_residual(
    y_stage26: np.ndarray,
    r_target_hat: np.ndarray,
    alpha_target: np.ndarray,
) -> np.ndarray:
    """
    Computes fused prediction:
        y_hat = y_stage26 + alpha * r_hat
    """
    y_s26 = np.asarray(y_stage26, dtype=np.float64)
    r_hat = np.asarray(r_target_hat, dtype=np.float64)
    alpha = np.asarray(alpha_target, dtype=np.float64)

    return y_s26 + alpha * r_hat
