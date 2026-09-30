"""
Stage 41 - Historical ~0.279 Recovery + Leakage-Safe Residual Stacking
Package Initialization & Constants
"""

import numpy as np

# Official frozen benchmark constants
BENCHMARK_N = 976
BENCHMARK_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Official frozen baseline (Stage 36 Champion)
STAGE36_CHAMPION = {
    "name": "Stage 36 Physics Fusion",
    "R2": 0.269270,
    "SSE": 1055.1831,
    "MAE": 0.7250,
    "RMSE": 1.0399,
    "Pearson_r": 0.5317,
    "alpha_A": 0.02,
    "alpha_B": 0.01,
}

# Stage 35 Baseline
STAGE35_BASELINE = {
    "name": "Stage 35 mmcsM Residual",
    "R2": 0.267025,
    "SSE": 1058.4244,
    "MAE": 0.7262,
    "RMSE": 1.0414,
    "Pearson_r": 0.5303,
}

# Stage 40 Candidate
STAGE40_CANDIDATE = {
    "name": "Stage 40 Complex-Calibrated Sign-to-Amplitude",
    "R2": 0.269818,
    "SSE": 1054.3916,
    "MAE": 0.7247,
    "RMSE": 1.0394,
    "Pearson_r": 0.5323,
}

def compute_capital_r2(y_true, y_pred, sst=BENCHMARK_SST):
    """Compute official capital R² = 1 - SSE / SST."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    sse = np.sum((y_true - y_pred) ** 2)
    return float(1.0 - sse / sst), float(sse)

def compute_metrics(y_true, y_pred, sst=BENCHMARK_SST):
    """Compute full evaluation metric dictionary."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    r2, sse = compute_capital_r2(y_true, y_pred, sst)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    
    # Pearson r
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        r = 0.0
    else:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
        
    return {
        "r2": r2,
        "sse": sse,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": r,
        "n": len(y_true),
        "sst": sst,
    }
