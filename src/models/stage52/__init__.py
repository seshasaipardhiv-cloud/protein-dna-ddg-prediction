"""
Stage 52: OOF Residual Signal Census + Orthogonal Multi-Expert Stack
Package Constants, Governance, and Invariants
"""

from pathlib import Path
import json
import time
import numpy as np

PROJECT_ROOT = Path("A:/project")
STAGE52_RESULTS_DIR = PROJECT_ROOT / "results" / "stage52"
STAGE52_SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage52_oof_residual_signal_stack"

# Benchmark constants (Permanently Frozen — never touch until Step 20)
BENCHMARK_N = 976
BENCHMARK_N_COMPLEXES = 93
BENCHMARK_SST = 1444.0118

# Training / development pool constants
TRAINING_N = 1180
TRAINING_N_COMPLEXES = 258

# Governance: Permanent Validated Champion and Provisional References
STAGE41_CHAMPION = {
    "name": "Stage 41 Leakage-Safe Residual Stacking",
    "r2": 0.278143,
    "sse": 1042.3707,
    "status": "PERMANENT_VALIDATED_CHAMPION"
}

STAGE47_WORKING_CHAMPION = {
    "name": "Stage 47 Quadratic Contact Mechanism Specialist",
    "r2": 0.280716,
    "sse": 1038.6539,
    "status": "CURRENT_WORKING_PROVISIONAL_CHAMPION"
}

HISTORICAL_REFERENCES = {
    "stage48": {"r2": 0.270525, "sse": 1053.3704, "status": "NO_IMPROVEMENT"},
    "stage49": {"r2": 0.263040, "sse": 1064.1793, "status": "NO_IMPROVEMENT"},
    "stage50": {"r2": 0.194255, "sse": 1163.5057, "status": "NO_IMPROVEMENT"},
    "stage51": {"r2": 0.266732, "sse": 1058.8483, "status": "NO_IMPROVEMENT"}
}

# Scoreboard targets to beat
TARGET_R2 = 0.280716
TARGET_SSE = 1038.6539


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
        "sse": sse,
        "r2": r2,
        "mae": mae,
        "rmse": rmse,
        "pearson_r": pearson_r,
        "n_samples": int(len(y_t))
    }


def compute_dev_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes development-pool capital R^2 using population SST."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    sst_dev = float(np.sum((y_t - np.mean(y_t)) ** 2))
    sse = float(np.sum((y_t - y_p) ** 2))
    if sst_dev < 1e-12:
        return 0.0
    return float(1.0 - sse / sst_dev)


def log_benchmark_access(script_name: str, purpose: str, allowed: bool = False, details: dict = None, reset: bool = False):
    """Enforces and logs access attempts to the frozen benchmark."""
    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    log_file = STAGE52_RESULTS_DIR / "BENCHMARK_ACCESS_LOG.json"
    
    entries = []
    if not reset and log_file.exists():
        try:
            with open(log_file, "r") as f:
                entries = json.load(f)
        except Exception:
            entries = []

    entry = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script": script_name,
        "purpose": purpose,
        "allowed": allowed,
        "details": details or {}
    }
    entries.append(entry)
    with open(log_file, "w") as f:
        json.dump(entries, f, indent=2)
    return entry
