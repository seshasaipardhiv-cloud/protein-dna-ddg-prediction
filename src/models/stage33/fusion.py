"""
Stage 33: Fusion of Stage 26 Global Prior with Gated Landscape
==============================================================
Fuses Stage 26 baseline prediction with dual-gated residual potential:
    y_hat = y_stage26 + alpha * r_hat_gated
"""

import numpy as np


def fuse_stage26_with_gated_landscape(
    y_stage26: np.ndarray,
    calibrated_gated_preds: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Fuses Stage 26 informative anchor with gated residual correction.
    """
    y26 = np.asarray(y_stage26, dtype=np.float64)
    r_hat = np.asarray(calibrated_gated_preds, dtype=np.float64)

    if abs(alpha) < 1e-12:
        return y26.copy()

    return y26 + alpha * r_hat
