"""
Stage 47 - Package Constants and Reference Targets
"""

from pathlib import Path
import numpy as np

PROJECT_ROOT = Path("A:/project")
STAGE47_RESULTS_DIR = PROJECT_ROOT / "results" / "stage47"

# Benchmark constants
BENCHMARK_N = 976
BENCHMARK_N_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

TRAINING_PROTEIN_N = 1180
TRAINING_N_COMPLEXES = 258

# Reference Baselines
STAGE41_CHAMPION = {
    "name": "Stage 41 Leakage-Safe Residual Stacking",
    "r2": 0.27814254,
    "sse": 1042.3707,
    "status": "VALIDATED_ZERO_SHOT_CHAMPION"
}

STAGE44_PROVISIONAL_REFERENCE = {
    "name": "Stage 44 Official PDA Residual Transport (beta = -0.05)",
    "r2": 0.280252,
    "sse": 1039.3252,
    "status": "FORMER_PROVISIONAL_REFERENCE"
}

STAGE46_WORKING_REFERENCE = {
    "name": "Stage 46 Normalized Contact Residual Specialist (beta = +0.25)",
    "r2": 0.280347,
    "sse": 1039.1880,
    "status": "WORKING_BEST_OBSERVED_PROVISIONAL_REFERENCE"
}

TARGET_R2 = 0.280347
TARGET_SSE = 1039.1880

def compute_capital_r2(sse: float, sst: float = BENCHMARK_SST) -> float:
    return float(1.0 - sse / sst)

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, sst: float = BENCHMARK_SST) -> dict:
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
