"""
Stage 4 Metrics Library
"""
import numpy as np
from scipy import stats

def compute_metrics(y_true, y_pred):
    """Calculates scientifically rigorous metrics with strict R^2 separation from r^2."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true = y_true[mask]
    y_pred = y_pred[mask]

    n = len(y_true)
    if n < 2:
        return {'n': n, 'r': 0.0, 'R2': -999.0, 'r2': 0.0, 'rho': 0.0, 'mae': 999.0, 'rmse': 999.0}

    # Strict R^2 = 1 - SSE / SST
    sse = np.sum((y_true - y_pred) ** 2)
    mean_y = np.mean(y_true)
    sst = np.sum((y_true - mean_y) ** 2)
    r2_actual = float(1.0 - (sse / sst)) if sst > 1e-12 else 0.0

    # Pearson r
    r_val, _ = stats.pearsonr(y_true, y_pred)
    r_val = float(r_val) if not np.isnan(r_val) else 0.0
    r2_pearson = float(r_val ** 2)

    # Spearman rho
    rho_val, _ = stats.spearmanr(y_true, y_pred)
    rho_val = float(rho_val) if not np.isnan(rho_val) else 0.0

    # MAE & RMSE
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    return {
        'n': n,
        'r': r_val,
        'R2': r2_actual,
        'r2': r2_pearson,
        'rho': rho_val,
        'mae': mae,
        'rmse': rmse
    }
