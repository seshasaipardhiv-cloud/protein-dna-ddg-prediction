"""
Stage 34: Inference & Scientific Safety Gate
============================================
Evaluates Capital R², SSE, Pearson r, Pearson r², MAE, and RMSE against
the frozen Stage 26 champion under the project's strict anti-rounding protocol.
"""

from typing import Dict, List, Tuple, Any, Optional
import numpy as np


STAGE26_BASELINE = {
    'SST': 1444.0118,
    'SSE': 1071.532825,
    'R2': 0.257947,
    'r': 0.5248,
    'MAE': 0.7308,
    'RMSE': 1.0478,
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = 1444.0118,
) -> Dict[str, float]:
    """
    Computes all standard project evaluation metrics.
    Capital R² = 1 - SSE / SST.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    errors = y_t - y_p
    sse = float(np.sum(errors ** 2))
    r2 = 1.0 - sse / sst

    # Pearson correlation
    if np.std(y_t) > 1e-8 and np.std(y_p) > 1e-8:
        r = float(np.corrcoef(y_t, y_p)[0, 1])
    else:
        r = 0.0

    r_sq = r ** 2
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    delta_sse = sse - STAGE26_BASELINE['SSE']
    delta_r2 = r2 - STAGE26_BASELINE['R2']

    return {
        'r2': r2,
        'sse': sse,
        'r': r,
        'r_squared_pearson': r_sq,
        'mae': mae,
        'rmse': rmse,
        'delta_sse': delta_sse,
        'delta_r2': delta_r2,
    }


def evaluate_stage34_safety_gate(
    candidate_r2: float,
    candidate_sse: float,
    delta_sse_threshold: float = -0.05,
    p_value: Optional[float] = None,
    boot_ci_lower: Optional[float] = None,
) -> Tuple[str, bool]:
    """
    Evaluates Stage 34 promotion requirements.
    Promotes ONLY if:
        1. candidate_r2 > Stage 26 R2
        2. candidate_sse < Stage 26 SSE
        3. delta_sse < delta_sse_threshold (-0.05 kcal/mol²)
        4. p_value < 0.05 (if provided)
        5. boot_ci_lower > 0.0 (if provided)
    Otherwise: KEEP STAGE26 CHAMPION.
    """
    base_r2 = STAGE26_BASELINE['R2']
    base_sse = STAGE26_BASELINE['SSE']
    d_sse = candidate_sse - base_sse

    # Check primary metric superiority
    beats_r2 = candidate_r2 > base_r2
    beats_sse = candidate_sse < base_sse
    meaningful_drop = d_sse < delta_sse_threshold

    passes_p = True if p_value is None else (p_value < 0.05)
    passes_boot = True if boot_ci_lower is None else (boot_ci_lower > 0.0)

    if beats_r2 and beats_sse and meaningful_drop and passes_p and passes_boot:
        return "PROMOTE STAGE34", True
    else:
        return "KEEP STAGE26 CHAMPION", False
