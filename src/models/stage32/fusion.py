"""
Fusion of Stage 26 Global Prior with Context-Conditioned Landscape (C-TML)
===========================================================================
Fuses Stage 26 baseline prediction with C-TML residual potential:
    y_hat = y_stage26 + alpha * r_hat_CTML
"""

import numpy as np


def fuse_stage26_with_context_landscape(
    y_stage26: np.ndarray,
    calibrated_ctml_preds: np.ndarray,
    alpha: float = 0.05,
) -> np.ndarray:
    """
    Fuses Stage 26 informative anchor with C-TML residual correction.
    y_stage26: shape (N,)
    calibrated_ctml_preds: shape (N,)
    alpha: shrinkage coefficient
    """
    y26 = np.asarray(y_stage26, dtype=np.float64)
    r_hat = np.asarray(calibrated_ctml_preds, dtype=np.float64)

    if abs(alpha) < 1e-12:
        return y26.copy()

    return y26 + alpha * r_hat
