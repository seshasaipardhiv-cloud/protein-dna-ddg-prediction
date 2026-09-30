"""
Stage 39: Risk-Calibrated Signed Residual Transport
===================================================
Core module: frozen constants, metrics, feature sets, and utilities.
"""

import numpy as np
from typing import Dict, Any, List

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

STAGE38_CANDIDATE: Dict[str, Any] = {
    'R2': 0.219488,
    'SSE': 1127.0691,
    'r': 0.5150,
    'MAE': 0.7729,
    'RMSE': 1.0746,
    'alpha_eff': 0.767755,
}

SST: float = 1444.0118
N_BENCH: int = 976
N_COMPLEXES_BENCH: int = 93
SEEDS: List[int] = [11, 22, 33, 44, 55]

# Feature names
PRIMARY_FEATURE_COLS: List[str] = [
    's_A',                  # Raw Channel-A prediction
    'abs_s_A',              # Absolute magnitude |s_A|
    'graph_norm_5A',        # Interface contact density within 5Å
    'graph_norm_10A',       # Contact density within 10Å
    'graph_grad_5_10',      # Contact density gradient
    'rin_degree',           # Network degree at interface
    'rin_closeness',        # Closeness centrality
    'blosum62_score',       # Substitution severity
    'delta_hydropathy',     # Physicochemical property shifts
    'delta_volume',
    'delta_charge',
    'is_dna',               # Protein-protein vs Protein-DNA
]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = SST,
) -> Dict[str, float]:
    """Computes R2, SSE, Pearson r, MAE, and RMSE."""
    err = y_true - y_pred
    sse = float(np.sum(err ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    std_p = np.std(y_pred)
    std_t = np.std(y_true)
    if std_p > 1e-12 and std_t > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
    else:
        r = 0.0
    return {'r2': r2, 'sse': sse, 'r': r, 'mae': mae, 'rmse': rmse}
