"""
Stage 40: Complex-Calibrated Sign-to-Amplitude Transport
========================================================
Core definitions, frozen constants, feature matrices, and export symbols.
"""

from typing import Dict, Any
import numpy as np

# Official frozen benchmarks and champions
SST = 1444.0118
N_BENCH = 976
N_COMPLEXES_BENCH = 93
SEEDS = [11, 22, 33, 44, 55]

STAGE36_CHAMPION = {
    'R2': 0.2692697401086409,
    'SSE': 1055.1831179001892,
    'r': 0.5316737578019666,
    'MAE': 0.7249798983267135,
    'RMSE': 1.039774131121848,
    'N': 976,
    'complexes': 93,
    'alpha_A': 0.02,
    'alpha_B': 0.01,
    'clip_bound': 1.0,
}

STAGE35_CHAMPION = {
    'R2': 0.2670250715615645,
    'SSE': 1058.4244457692564,
    'r': 0.5303122946363882,
    'MAE': 0.7261523264006928,
    'RMSE': 1.0413699037339839,
    'N': 976,
    'complexes': 93,
}

PRIMARY_FEATURE_COLS = [
    's_A',
    'abs_s_A',
    'graph_norm_5A',
    'graph_norm_10A',
    'graph_grad_5_10',
    'rin_degree',
    'rin_closeness',
    'blosum62_score',
    'delta_hydropathy',
    'delta_volume',
    'delta_charge',
    'is_dna',
]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = SST,
) -> Dict[str, float]:
    """
    Computes standard benchmark metrics:
    - Capital R² = 1 - SSE / SST
    - SSE = sum((y_true - y_pred)^2)
    - Pearson correlation r
    - MAE = mean(|y_true - y_pred|)
    - RMSE = sqrt(mean((y_true - y_pred)^2))
    """
    err = y_true - y_pred
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    if std_t > 1e-12 and std_p > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0

    return {
        'r2': r2,
        'sse': sse,
        'r': r,
        'mae': mae,
        'rmse': rmse,
    }
