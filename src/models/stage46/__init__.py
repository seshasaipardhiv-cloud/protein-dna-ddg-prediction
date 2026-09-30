"""
Stage 46 - Official PDA Contact-Field Residual Transfer
Package Initialization & Constants
"""

import numpy as np
from scipy.stats import pearsonr, spearmanr

# Official frozen benchmark constants
BENCHMARK_N = 976
BENCHMARK_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Stage 41 Validated Zero-Shot Champion (Permanent Baseline)
STAGE41_CHAMPION = {
    "name": "Stage 41 Leakage-Safe Residual Stacking",
    "R2": 0.27814254,
    "SSE": 1042.3707,
    "MAE": 0.720366,
    "RMSE": 1.033442,
    "Pearson_r": 0.536576,
}

# Stage 44 Provisional Reference (Best Observed Benchmark Result)
STAGE44_PROVISIONAL_REFERENCE = {
    "name": "Stage 44 Global PDA Residual Reference (beta=-0.05)",
    "R2": 0.280252,
    "SSE": 1039.3252,
    "MAE": 0.7179,
    "RMSE": 1.0319,
    "Pearson_r": 0.5353,
    "delta_R2_vs_s41": 0.002109,
    "delta_SSE_vs_s41": -3.0455,
    "bootstrap_95ci_delta_r2": [-0.000250, 0.004537],
    "is_statistically_validated": False,
}

# Stage 46 Promotion Targets
STAGE46_TARGET = {
    "R2_to_beat": 0.280252,
    "SSE_to_beat": 1039.3252,
}

def compute_capital_r2(y_true, y_pred, sst=BENCHMARK_SST):
    """Compute official capital R² = 1 - SSE / SST."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sse = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - sse / sst), sse

def compute_metrics(y_true, y_pred, sst=BENCHMARK_SST):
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
