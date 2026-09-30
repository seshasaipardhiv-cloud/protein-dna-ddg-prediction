"""
Stage 38: Unconstrained Channel-A Residual Transport
=====================================================
Core module: frozen constants, metrics, and shared utilities.
"""

import numpy as np
from typing import Dict, Any, List, Optional, Tuple

# ─── Frozen champion scores ────────────────────────────────────────────────

STAGE36_CHAMPION: Dict[str, Any] = {
    'R2': 0.269270,
    'SSE': 1055.1831,
    'r': 0.5317,
    'MAE': 0.7250,
    'RMSE': 1.0399,
    'alpha_A': 0.02,
    'alpha_B': 0.01,
}

STAGE35_CHAMPION: Dict[str, Any] = {
    'R2': 0.267025,
    'SSE': 1058.4244,
    'r': 0.5303,
    'MAE': 0.7262,
    'RMSE': 1.0414,
}

SST = 1444.0118
N_BENCH = 976

# ─── Channel A feature sets ────────────────────────────────────────────────

GRAPH_SHELL_COLS: List[str] = [
    'graph_norm_5A', 'graph_norm_10A', 'graph_norm_15A', 'graph_norm_20A',
    'graph_grad_5_10', 'graph_grad_10_15', 'graph_grad_15_20',
    'graph_z5_0', 'graph_z5_1', 'graph_z5_2', 'graph_z5_3',
    'graph_z10_0', 'graph_z10_1', 'graph_z10_2', 'graph_z10_3',
]

PHYSCHEM_COLS: List[str] = [
    'wt_hydropathy', 'mut_hydropathy', 'delta_hydropathy',
    'wt_polarity', 'mut_polarity', 'delta_polarity',
    'wt_volume', 'mut_volume', 'delta_volume',
    'wt_charge', 'mut_charge', 'delta_charge',
    'wt_pI', 'mut_pI', 'delta_pI',
    'wt_mw', 'mut_mw', 'delta_mw',
    'wt_aromatic', 'mut_aromatic', 'delta_aromatic',
    'delta_cf_helix', 'delta_cf_sheet',
    'blosum62_score', 'is_to_alanine', 'is_from_alanine',
]

CHANNEL_A_ALL_COLS: List[str] = GRAPH_SHELL_COLS + PHYSCHEM_COLS


# ─── Metrics ──────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    sst: float = SST) -> Dict[str, float]:
    err = y_true - y_pred
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    if np.std(y_pred) > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0
    return {'r2': r2, 'sse': sse, 'r': r, 'mae': mae, 'rmse': rmse}


def fuse_prediction(y_base: np.ndarray, p_A: np.ndarray,
                    alpha: float, center: bool = True,
                    clip_bound: float = 0.0) -> np.ndarray:
    """Stage38 fusion: y = y_base + alpha * p_A (optionally centered/clipped)."""
    corr = (p_A - np.mean(p_A)) if center else p_A.copy()
    if clip_bound > 0:
        corr = np.clip(corr, -clip_bound, clip_bound)
    return y_base + alpha * corr


def direction_labels(r: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """Return +1/-1 direction labels; 0 for near-zero residuals."""
    labels = np.sign(r)
    labels[np.abs(r) <= tol] = 0
    return labels


def sign_accuracy(r_true: np.ndarray, p_pred: np.ndarray,
                  tol: float = 0.0) -> Dict[str, float]:
    """Compute sign agreement between predicted and actual residuals."""
    mask = np.abs(r_true) > tol
    if mask.sum() == 0:
        return {'accuracy': np.nan, 'n': 0}
    s_true = np.sign(r_true[mask])
    s_pred = np.sign(p_pred[mask])
    acc = float(np.mean(s_true == s_pred))
    # Balanced accuracy
    pos = s_true == 1
    neg = s_true == -1
    ba = 0.5 * (np.mean(s_pred[pos] == 1) if pos.sum() > 0 else 0.5) + \
         0.5 * (np.mean(s_pred[neg] == -1) if neg.sum() > 0 else 0.5)
    return {'accuracy': acc, 'balanced_accuracy': ba, 'n': int(mask.sum())}
