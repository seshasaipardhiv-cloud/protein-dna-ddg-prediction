"""
Stage 42: PDA-MutPred Exact Parity -> Zero-Shot Transfer -> Improvement
========================================================================
Core definitions, baseline constants, and metric evaluation routines.
"""

from typing import Dict, Any, Tuple
import numpy as np

# Official Stage 41 Champion Baseline
CHAMPION_NAME = "Stage41"
CHAMPION_R2 = 0.278143
CHAMPION_SSE = 1042.3707
CHAMPION_PEARSON_R = 0.5366
CHAMPION_MAE = 0.7204
CHAMPION_RMSE = 1.0334

BENCHMARK_N = 976
BENCHMARK_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Published PDA-MutPred Targets (Harini et al., 2026)
PAPER_REPORTED_PEARSON_R = 0.69
PAPER_REPORTED_MAE = 0.73
PAPER_BLIND_TEST_PEARSON_R = 0.65
PAPER_MUTATIONS = 1169
PAPER_COMPLEXES = 256


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sst: float = BENCHMARK_SST,
) -> Dict[str, float]:
    """
    Computes standard regression metrics strictly respecting project conventions.
    
    Capital R² is computed as:
        R² = 1 - SSE / SST
    
    Pearson r is the linear correlation coefficient between true and predicted values.
    DO NOT equate Pearson r or r² with Capital R².
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    
    errors = y_true - y_pred
    sse = float(np.sum(errors ** 2))
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    
    # Capital R²
    if sst is None or sst <= 0:
        actual_sst = float(np.sum((y_true - np.mean(y_true)) ** 2))
        r2 = 1.0 - (sse / actual_sst) if actual_sst > 1e-12 else 0.0
    else:
        r2 = 1.0 - (sse / sst)
        
    # Pearson r
    if np.std(y_true) > 1e-12 and np.std(y_pred) > 1e-12:
        r = float(np.corrcoef(y_true, y_pred)[0, 1])
        if np.isnan(r):
            r = 0.0
    else:
        r = 0.0
        
    return {
        "capital_R2": r2,
        "SSE": sse,
        "Pearson_r": r,
        "MAE": mae,
        "RMSE": rmse,
        "N": len(y_true),
    }
