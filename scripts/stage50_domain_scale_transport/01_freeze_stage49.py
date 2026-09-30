"""
Stage 50 - Step 01: Freeze Governance & Baselines
Implements Section 0:
  - Validated Champion: Stage 41 (R2 = 0.278143, SSE = 1042.3707) - Permanent
  - Working Provisional Reference: Stage 47 (R2 = 0.280716, SSE = 1038.6539) - Retained (Unvalidated)
  - Stage 48 Reference: R2 = 0.270525, SSE = 1053.3704 (NO_IMPROVEMENT)
  - Stage 49 Reference: R2 = 0.263040, SSE = 1064.1793 (NO_IMPROVEMENT)
  - Benchmark invariants: N = 976, 93 unseen complexes, SST = 1444.0118
Outputs:
  - results/stage50/stage50_baseline_freeze.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage50 import (
    STAGE50_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE46_HISTORICAL_REFERENCE,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    STAGE49_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)

def run_freeze_stage49():
    print("=" * 80)
    print("STAGE 50 - STEP 01: FREEZE GOVERNANCE & PREVIOUS STAGES")
    print("=" * 80)

    STAGE50_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify Frozen Benchmark Predictions from Stage 41, 47, 48, 49
    s41_path = PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv"
    s47_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv"
    s48_path = PROJECT_ROOT / "results" / "stage48" / "STAGE48_PREDICTIONS.csv"
    s49_path = PROJECT_ROOT / "results" / "stage49" / "STAGE49_PREDICTIONS.csv"

    for p in [s41_path, s47_path, s48_path, s49_path]:
        assert p.exists(), f"Missing reference file: {p}"

    df41 = pd.read_csv(s41_path)
    df47 = pd.read_csv(s47_path)
    df48 = pd.read_csv(s48_path)
    df49 = pd.read_csv(s49_path)

    assert len(df41) == BENCHMARK_N, f"Row count mismatch in S41: {len(df41)} != {BENCHMARK_N}"
    assert len(df47) == BENCHMARK_N, f"Row count mismatch in S47: {len(df47)} != {BENCHMARK_N}"
    assert len(df48) == BENCHMARK_N, f"Row count mismatch in S48: {len(df48)} != {BENCHMARK_N}"
    assert len(df49) == BENCHMARK_N, f"Row count mismatch in S49: {len(df49)} != {BENCHMARK_N}"

    y_true = df41["y_true"].values.astype(np.float64)
    y41 = df41["y_stage41"].values.astype(np.float64)
    y47 = df47["y_stage47"].values.astype(np.float64)
    y48 = df48["y_stage48"].values.astype(np.float64)
    y49 = df49["y_stage49"].values.astype(np.float64)

    m41 = compute_metrics(y_true, y41)
    m47 = compute_metrics(y_true, y47)
    m48 = compute_metrics(y_true, y48)
    m49 = compute_metrics(y_true, y49)

    print("Verified Reference Metrics on Frozen Benchmark:")
    print(f"  Stage 41 (Validated Champion):       R2 = {m41['r2']:.6f}, SSE = {m41['sse']:.4f}")
    print(f"  Stage 47 (Provisional Reference):    R2 = {m47['r2']:.6f}, SSE = {m47['sse']:.4f}")
    print(f"  Stage 48 (Pre-Reg Contact Transport):R2 = {m48['r2']:.6f}, SSE = {m48['sse']:.4f}")
    print(f"  Stage 49 (Complex Meta-Transport):   R2 = {m49['r2']:.6f}, SSE = {m49['sse']:.4f}")

    assert abs(m41["r2"] - STAGE41_CHAMPION["r2"]) < 1e-5, "Stage 41 R2 mismatch"
    assert abs(m47["r2"] - STAGE47_WORKING_CHAMPION["r2"]) < 1e-5, "Stage 47 R2 mismatch"
    assert abs(m48["r2"] - STAGE48_AUDIT_REFERENCE["r2"]) < 1e-5, "Stage 48 R2 mismatch"
    assert abs(m49["r2"] - STAGE49_AUDIT_REFERENCE["r2"]) < 1e-5, "Stage 49 R2 mismatch"

    freeze_summary = {
        "stage": 50,
        "benchmark_constants": {
            "n_mutations": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "sst": BENCHMARK_SST
        },
        "target_thresholds": {
            "target_r2_to_beat": TARGET_R2,
            "target_sse_to_beat": TARGET_SSE
        },
        "baselines": {
            "stage41_validated_champion": m41,
            "stage47_provisional_champion": m47,
            "stage48_audit_reference": m48,
            "stage49_audit_reference": m49
        },
        "governance_status": {
            "stage41": "VALIDATED_ZERO_SHOT_BASELINE_CHAMPION",
            "stage47": "CURRENT_WORKING_PROVISIONAL_CHAMPION",
            "stage48": "NO_IMPROVEMENT",
            "stage49": "NO_IMPROVEMENT"
        }
    }

    out_file = STAGE50_RESULTS_DIR / "stage50_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_summary, f, indent=2)

    print(f"\n[OK] Governance freeze saved successfully to: {out_file}")
    print("=" * 80)

if __name__ == "__main__":
    run_freeze_stage49()
