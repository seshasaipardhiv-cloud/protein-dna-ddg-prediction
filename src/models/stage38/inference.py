"""
Stage 38: Inference
===================
Frozen benchmark prediction formula for Stage 38:
    y38 = y_base + alpha * (p_A - mean(p_A))
"""

import numpy as np


def make_final_prediction(
    y_base: np.ndarray,
    p_A: np.ndarray,
    alpha: float,
    center: bool = True,
) -> np.ndarray:
    """
    Stage38 final prediction:
        y38 = y_base + alpha * (p_A - mean(p_A))
    """
    corr = (p_A - np.mean(p_A)) if center else p_A.copy()
    return y_base + alpha * corr
