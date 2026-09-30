"""
Stage 31: Inference, Benchmark Metrics & Authoritative Safety Gate
==================================================================
Computes primary and secondary benchmark metrics:
    R² = 1 - SSE / 1444.0118
    SSE = Σ (y_true - y_pred)²
    r = Pearson correlation
    MAE = (1/N) Σ |y_true - y_pred|
    RMSE = sqrt((1/N) Σ (y_true - y_pred)²)

Enforces Authoritative Promotion Rule:
    PROMOTE STAGE31 iff full-precision R² > 0.257947 and SSE < 1071.532825
    with genuine, non-rounding improvement (ΔSSE < -0.05).
    Otherwise: KEEP STAGE26 CHAMPION.
"""

from typing import Dict, Tuple
import numpy as np

SST_BENCHMARK = 1444.0118
S26_CHAMPION_R2 = 0.257947
S26_CHAMPION_SSE = 1071.532825
S26_CHAMPION_R = 0.5248
S26_CHAMPION_MAE = 0.7308
S26_CHAMPION_RMSE = 1.0478

STAGE26_BASELINE = {
    'sst': SST_BENCHMARK,
    'r2': S26_CHAMPION_R2,
    'sse': S26_CHAMPION_SSE,
    'r': S26_CHAMPION_R,
    'pearson_r': S26_CHAMPION_R,
    'mae': S26_CHAMPION_MAE,
    'rmse': S26_CHAMPION_RMSE,
}


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = SST_BENCHMARK,
) -> Dict[str, float]:
    """
    Computes primary and secondary benchmark metrics.
    """
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = len(yt)
    assert len(yp) == n, f"Dimension mismatch: {len(yp)} vs {n}"

    diff = yt - yp
    sse = float(np.sum(diff ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    s_yt = np.std(yt)
    s_yp = np.std(yp)
    if s_yt > 1e-9 and s_yp > 1e-9:
        r = float(np.corrcoef(yt, yp)[0, 1])
        if np.isnan(r):
            r = 0.0
    else:
        r = 0.0

    return {
        'n': int(n),
        'sst': float(sst),
        'r2': r2,
        'sse': sse,
        'r': r,
        'pearson_r': r,
        'r_squared': r ** 2,
        'mae': mae,
        'rmse': rmse,
    }


def evaluate_stage31_safety_gate(
    r2_cand: float,
    sse_cand: float,
    r2_champ: float = S26_CHAMPION_R2,
    sse_champ: float = S26_CHAMPION_SSE,
    min_delta_sse: float = -0.05,
) -> Tuple[str, bool]:
    """
    Enforces the strict anti-rounding safety gate:
    Requires genuine, reproducible improvement (ΔSSE < min_delta_sse).
    """
    delta_sse = sse_cand - sse_champ
    is_better = (r2_cand > r2_champ) and (delta_sse < min_delta_sse)
    if is_better:
        return "PROMOTE STAGE31", True
    else:
        return "KEEP STAGE26 CHAMPION", False
