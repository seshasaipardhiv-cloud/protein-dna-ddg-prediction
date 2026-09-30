"""
Stage 36: Residual Clipping
===========================
Implements bounded clipping evaluated in Section 32:
- No clipping
- ±0.05 kcal/mol
- ±0.10 kcal/mol
- ±0.15 kcal/mol
- ±1.00 kcal/mol
- Adaptive quantile clipping
"""

from typing import Union
import numpy as np


def clip_channel_prediction(
    pred: np.ndarray,
    clip_bound: Union[float, None] = 1.0,
) -> np.ndarray:
    """
    Clips channel predictions to [-clip_bound, +clip_bound].
    If clip_bound is None or <= 0, returns unclipped predictions.
    """
    if clip_bound is None or clip_bound <= 0:
        return pred.copy()
    return np.clip(pred, -clip_bound, clip_bound)


def compute_adaptive_clip_bound(
    pred_train: np.ndarray,
    quantile: float = 0.99,
) -> float:
    """
    Determines an adaptive clip bound from training predictions using a symmetric percentile.
    """
    abs_preds = np.abs(pred_train)
    bound = float(np.quantile(abs_preds, quantile))
    return max(0.05, min(bound, 2.0))
