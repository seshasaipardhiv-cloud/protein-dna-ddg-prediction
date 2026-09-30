"""
Stage 50 - Package Constants, Champion Governance, and Reference Targets
Domain-Scale Residual Transport + Target-Distribution Calibration
"""

from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("A:/project")
STAGE50_RESULTS_DIR = PROJECT_ROOT / "results" / "stage50"
STAGE50_SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage50_domain_scale_transport"

# Benchmark constants (Permanently Frozen)
BENCHMARK_N = 976
BENCHMARK_N_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

TRAINING_PROTEIN_N = 1180
TRAINING_N_COMPLEXES = 258

# Reference Baselines & Champion Governance
STAGE41_CHAMPION = {
    "name": "Stage 41 Leakage-Safe Residual Stacking",
    "r2": 0.278143,
    "sse": 1042.3707,
    "status": "VALIDATED_ZERO_SHOT_BASELINE_CHAMPION"
}

STAGE46_HISTORICAL_REFERENCE = {
    "name": "Stage 46 Normalized Contact Residual Specialist",
    "r2": 0.280347,
    "sse": 1039.1880,
    "status": "HISTORICAL_PROVISIONAL_REFERENCE"
}

STAGE47_WORKING_CHAMPION = {
    "name": "Stage 47 Quadratic Contact Mechanism Specialist",
    "r2": 0.280716,
    "sse": 1038.6539,
    "status": "CURRENT_WORKING_PROVISIONAL_CHAMPION"
}

STAGE48_AUDIT_REFERENCE = {
    "name": "Stage 48 Pre-Registered Contact Transport",
    "r2": 0.270525,
    "sse": 1053.3704,
    "status": "NO_IMPROVEMENT"
}

STAGE49_AUDIT_REFERENCE = {
    "name": "Stage 49 Complex-Conditional Amplitude Meta-Transport",
    "r2": 0.263040,
    "sse": 1064.1793,
    "status": "NO_IMPROVEMENT"
}

# Numerical targets to beat on frozen benchmark
TARGET_R2 = 0.280716
TARGET_SSE = 1038.6539

def compute_capital_r2(sse: float, sst: float = BENCHMARK_SST) -> float:
    """Computes Capital R^2 = 1 - SSE / SST. Never report Pearson r^2 as R^2."""
    return float(1.0 - sse / sst)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sst: float = BENCHMARK_SST) -> dict:
    """Computes comprehensive regression metrics with Capital R^2."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    residuals = y_t - y_p
    sse = float(np.sum(residuals ** 2))
    r2 = float(1.0 - sse / sst)
    mae = float(np.mean(np.abs(residuals)))
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    
    std_t = float(np.std(y_t))
    std_p = float(np.std(y_p))
    if std_t > 1e-8 and std_p > 1e-8:
        pearson_r = float(np.corrcoef(y_t, y_p)[0, 1])
    else:
        pearson_r = 0.0

    return {
        "sse": sse,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
        "n_samples": len(y_t)
    }
