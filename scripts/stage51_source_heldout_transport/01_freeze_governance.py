"""
Stage 51 - Step 01: Freeze Governance & Baselines
Implements Section 0:
  - Validated Champion: Stage 41 (R2 = 0.278143, SSE = 1042.3707) - Permanent
  - Working Provisional Reference: Stage 47 (R2 = 0.280716, SSE = 1038.6539)
  - Stages 48, 49, 50: All NO_IMPROVEMENT
  - Benchmark invariants: N = 976, 93 unseen complexes, SST = 1444.0118
  - CRITICAL: No benchmark data is touched until Step 18.
Outputs:
  - results/stage51/stage51_baseline_freeze.json
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage51 import (
    STAGE51_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    STAGE49_AUDIT_REFERENCE,
    STAGE50_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)


def run_freeze():
    print("=" * 80)
    print("STAGE 51 - STEP 01: FREEZE GOVERNANCE & PREVIOUS STAGES")
    print("=" * 80)

    STAGE51_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify all frozen benchmark prediction files exist
    s41_path = PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv"
    s47_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv"
    s48_path = PROJECT_ROOT / "results" / "stage48" / "STAGE48_PREDICTIONS.csv"
    s49_path = PROJECT_ROOT / "results" / "stage49" / "STAGE49_PREDICTIONS.csv"
    s50_path = PROJECT_ROOT / "results" / "stage50" / "STAGE50_PREDICTIONS.csv"

    for p in [s41_path, s47_path, s48_path, s49_path, s50_path]:
        assert p.exists(), f"Missing reference file: {p}"

    df41 = pd.read_csv(s41_path)
    df47 = pd.read_csv(s47_path)
    df48 = pd.read_csv(s48_path)
    df49 = pd.read_csv(s49_path)
    df50 = pd.read_csv(s50_path)

    assert len(df41) == BENCHMARK_N, f"Stage41 row count mismatch: {len(df41)} vs {BENCHMARK_N}"
    assert len(df47) == BENCHMARK_N, f"Stage47 row count mismatch: {len(df47)} vs {BENCHMARK_N}"
    assert len(df48) == BENCHMARK_N, f"Stage48 row count mismatch: {len(df48)} vs {BENCHMARK_N}"
    assert len(df49) == BENCHMARK_N, f"Stage49 row count mismatch: {len(df49)} vs {BENCHMARK_N}"
    assert len(df50) == BENCHMARK_N, f"Stage50 row count mismatch: {len(df50)} vs {BENCHMARK_N}"

    y_true = df41["y_true"].values.astype(np.float64)
    y41    = df41["y_stage41"].values.astype(np.float64)
    y47    = df47["y_stage47"].values.astype(np.float64)
    y48    = df48["y_stage48"].values.astype(np.float64)
    y49    = df49["y_stage49"].values.astype(np.float64)
    y50    = df50["y_stage50"].values.astype(np.float64)

    m41 = compute_metrics(y_true, y41)
    m47 = compute_metrics(y_true, y47)
    m48 = compute_metrics(y_true, y48)
    m49 = compute_metrics(y_true, y49)
    m50 = compute_metrics(y_true, y50)

    print("Verified Reference Metrics on Frozen Benchmark:")
    print(f"  Stage 41 (Validated Champion):           R2 = {m41['r2']:.6f}, SSE = {m41['sse']:.4f}")
    print(f"  Stage 47 (Provisional Reference):        R2 = {m47['r2']:.6f}, SSE = {m47['sse']:.4f}")
    print(f"  Stage 48 (NO_IMPROVEMENT):               R2 = {m48['r2']:.6f}, SSE = {m48['sse']:.4f}")
    print(f"  Stage 49 (NO_IMPROVEMENT):               R2 = {m49['r2']:.6f}, SSE = {m49['sse']:.4f}")
    print(f"  Stage 50 (NO_IMPROVEMENT):               R2 = {m50['r2']:.6f}, SSE = {m50['sse']:.4f}")
    print(f"\n  Target: R2 > {TARGET_R2:.6f}, SSE < {TARGET_SSE:.4f}")

    # Verify governance matches recorded constants
    assert abs(m41["r2"] - STAGE41_CHAMPION["r2"]) < 1e-4, f"Stage 41 R2 mismatch: {m41['r2']} vs {STAGE41_CHAMPION['r2']}"
    assert abs(m47["r2"] - STAGE47_WORKING_CHAMPION["r2"]) < 1e-4, f"Stage 47 R2 mismatch: {m47['r2']} vs {STAGE47_WORKING_CHAMPION['r2']}"
    assert abs(m48["r2"] - STAGE48_AUDIT_REFERENCE["r2"]) < 1e-4, f"Stage 48 R2 mismatch: {m48['r2']} vs {STAGE48_AUDIT_REFERENCE['r2']}"
    assert abs(m49["r2"] - STAGE49_AUDIT_REFERENCE["r2"]) < 1e-4, f"Stage 49 R2 mismatch: {m49['r2']} vs {STAGE49_AUDIT_REFERENCE['r2']}"

    freeze_summary = {
        "stage": 51,
        "scientific_objective": (
            "Source-Held-Out Residual Transport: Determine whether the contact residual "
            "can be transported to a genuinely unseen measurement/source cohort without "
            "using any benchmark information. Transport operators are selected exclusively "
            "via source-held-out pseudo-benchmarks inside the development pool."
        ),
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
            "stage49_audit_reference": m49,
            "stage50_audit_reference": m50
        },
        "governance_status": {
            "stage41": "VALIDATED_ZERO_SHOT_BASELINE_CHAMPION",
            "stage47": "CURRENT_WORKING_PROVISIONAL_CHAMPION",
            "stage48": "NO_IMPROVEMENT",
            "stage49": "NO_IMPROVEMENT",
            "stage50": "NO_IMPROVEMENT"
        },
        "critical_protocol_note": (
            "NO benchmark data may be accessed until Step 18 (final_benchmark.py). "
            "All candidate selection, coefficient selection, and stopping decisions are "
            "made exclusively from source-held-out development CV."
        )
    }

    out_file = STAGE51_RESULTS_DIR / "stage51_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_summary, f, indent=2)

    print(f"\n[OK] Governance freeze saved to: {out_file}")
    print("=" * 80)


if __name__ == "__main__":
    run_freeze()
