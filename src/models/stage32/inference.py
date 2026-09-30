"""
Inference Metrics & Anti-Rounding Promotion Safety Gate
=======================================================
Evaluates full-precision benchmark metrics against Stage 26 frozen baseline
and enforces strict safety gate rules against floating-point noise promotions.
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional


STAGE26_BASELINE = {
    'N': 976,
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
    Computes official benchmark metrics.
    Official R2 = 1.0 - SSE / 1444.0118
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    sse = float(np.sum((y_t - y_p) ** 2))
    r2 = float(1.0 - sse / sst)
    corr = float(np.corrcoef(y_t, y_p)[0, 1]) if np.std(y_p) > 1e-12 else 0.0
    mae = float(np.mean(np.abs(y_t - y_p)))
    rmse = float(np.sqrt(np.mean((y_t - y_p) ** 2)))

    return {
        'sse': sse,
        'r2': r2,
        'r': corr,
        'mae': mae,
        'rmse': rmse,
        'delta_sse': sse - STAGE26_BASELINE['SSE'],
        'delta_r2': r2 - STAGE26_BASELINE['R2'],
    }


def evaluate_stage32_safety_gate(
    r2: float,
    sse: float,
    min_sse_delta: float = -0.05,
    p_val: Optional[float] = None,
    ci_lower: Optional[float] = None,
) -> Tuple[str, bool]:
    """
    Applies the Stage 32 promotion safety protocol:
    1. Full precision R2 > Stage 26 R2 (0.257947)
    2. Full precision SSE < Stage 26 SSE (1071.532825)
    3. Meaningful non-rounding delta: delta_sse < min_sse_delta (-0.05 kcal/mol^2)
    4. If p-value provided: p < 0.05
    5. If CI provided: lower bound > 0.0
    """
    base_r2 = STAGE26_BASELINE['R2']
    base_sse = STAGE26_BASELINE['SSE']
    delta_sse = sse - base_sse

    if r2 <= base_r2 or sse >= base_sse:
        return "KEEP STAGE26 CHAMPION", False

    # Anti-rounding noise threshold check
    if delta_sse > min_sse_delta:
        # Microscopic noise improvement (e.g. -0.0001) is strictly rejected
        return "KEEP STAGE26 CHAMPION", False

    # Statistical significance checks
    if p_val is not None and p_val >= 0.05:
        return "KEEP STAGE26 CHAMPION", False

    if ci_lower is not None and ci_lower <= 0.0:
        return "KEEP STAGE26 CHAMPION", False

    return "PROMOTE STAGE32", True
