"""
Stage 45 - Protein-Specific Official PDA Residual Transport
Package Initialization & Constants
"""

import numpy as np
from scipy.stats import pearsonr, spearmanr

# Official frozen benchmark constants
BENCHMARK_N = 976
BENCHMARK_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Official frozen champion (Stage 41)
STAGE41_CHAMPION = {
    "name": "Stage 41 Leakage-Safe Residual Stacking",
    "R2": 0.27814254,
    "SSE": 1042.3707,
    "MAE": 0.720366,
    "RMSE": 1.033442,
    "Pearson_r": 0.536576,
    "beta_s37": 0.10,
    "beta_s40": 0.10,
}

# Standalone PDA-MutPred on Benchmark (from Stage 44)
PDA_STANDALONE_BENCHMARK = {
    "name": "Official PDA-MutPred Standalone",
    "R2": -0.097253,
    "SSE": 1584.4471,
    "MAE": 0.9806,
    "RMSE": 1.2741,
    "Pearson_r": 0.2243,
}

def compute_capital_r2(y_true, y_pred, sst=None):
    """Compute official capital R² = 1 - SSE / SST."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sse = float(np.sum((y_true - y_pred) ** 2))
    if sst is None:
        sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return float(1.0 - sse / sst), sse

def compute_metrics(y_true, y_pred, sst=None):
    """Compute full evaluation metric dictionary."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    r2, sse = compute_capital_r2(y_true, y_pred, sst=sst)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    
    if len(y_true) > 1 and np.std(y_pred) > 1e-12:
        r, pval = pearsonr(y_true, y_pred)
        rho, rho_pval = spearmanr(y_true, y_pred)
    else:
        r, pval = 0.0, 1.0
        rho, rho_pval = 0.0, 1.0
        
    return {
        "r2": r2,
        "sse": sse,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": float(r),
        "pearson_pval": float(pval),
        "spearman_rho": float(rho),
        "spearman_pval": float(rho_pval),
        "n_samples": len(y_true),
    }
