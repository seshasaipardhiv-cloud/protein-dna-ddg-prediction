"""
Stage 55: Safe Policy Learning for Residual Interventions + Counterfactual Utility Model
Package Constants, Governance Rules, Invariants, and Evaluation Metrics
"""

from pathlib import Path
import json
import time
import numpy as np

PROJECT_ROOT = Path("A:/project")
STAGE55_RESULTS_DIR = PROJECT_ROOT / "results" / "stage55"
STAGE55_SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage55_safe_policy_learning"

# Benchmark constants (Permanently Frozen — never touch until Step 23)
BENCHMARK_N = 976
BENCHMARK_N_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Training / development pool constants
TRAINING_N = 1180
TRAINING_N_COMPLEXES = 258

# Governance: Stage 54 is the New Permanent Working Baseline
STAGE54_BASELINE = {
    "name": "Stage 54 Bayes-Optimal Selective Residual Field",
    "r2": 0.280815,
    "sse": 1038.5119,
    "pearson_r": 0.5376,
    "mae": 0.7204,
    "rmse": 1.0315,
    "status": "PERMANENT_WORKING_BASELINE"
}

STAGE54_BENCH_R2 = 0.280815
STAGE54_BENCH_SSE = 1038.5119

# Scoreboard targets to beat (Compare ONLY against Stage 54)
TARGET_R2 = 0.280815
TARGET_SSE = 1038.5119

# Standard Discrete Action Grids
STANDARD_ACTION_GRID = np.array([
    0.000, -0.050, -0.030, -0.020, -0.010, -0.005,
    +0.005, +0.010, +0.020, +0.030, +0.050
], dtype=np.float64)

COMPACT_ACTION_GRID = np.array([
    0.000, -0.040, -0.020, -0.010, -0.005, -0.0025,
    +0.0025, +0.005, +0.010, +0.020, +0.040
], dtype=np.float64)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    sst: float = BENCHMARK_SST) -> dict:
    """Computes comprehensive regression metrics with Capital R^2.
    Capital R^2 = 1 - SSE/SST. Never report Pearson r^2 as R^2."""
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
        "r2": r2,
        "sse": sse,
        "pearson_r": pearson_r,
        "mae": mae,
        "rmse": rmse,
        "n": len(y_t)
    }


def compute_dev_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes standard dev R^2 relative to development pool variance."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    sst_dev = float(np.sum((y_t - np.mean(y_t)) ** 2))
    sse = float(np.sum((y_t - y_p) ** 2))
    return float(1.0 - sse / sst_dev) if sst_dev > 0 else 0.0


def log_benchmark_access(step_name: str, allowed: bool, details: dict = None):
    """Enforces and logs access to the sealed benchmark dataset."""
    log_file = STAGE55_RESULTS_DIR / "BENCHMARK_ACCESS_LOG.json"
    entry = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "step_name": step_name,
        "access_allowed": allowed,
        "details": details or {}
    }
    entries = []
    if log_file.exists():
        try:
            with open(log_file, "r") as f:
                entries = json.load(f)
        except Exception:
            entries = []
    entries.append(entry)
    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(log_file, "w") as f:
        json.dump(entries, f, indent=2)
    if not allowed:
        raise PermissionError(
            f"BENCHMARK ACCESS VIOLATION in {step_name}: Benchmark is strictly sealed prior to Step 23!"
        )
