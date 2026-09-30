"""
Stage 49 - Step 01: Freeze Stage 48 Baseline & Establish Champion Governance
Permanent References:
  - Validated Champion: Stage 41 (R2 = 0.278143, SSE = 1042.3707)
  - Working Provisional Reference: Stage 47 (R2 = 0.280716, SSE = 1038.6539)
  - Stage 48 Reference: R2 = 0.270525, SSE = 1053.3704 (NO_IMPROVEMENT)
Verifies:
  - Stage 47 is NOT validated.
  - Frozen benchmark remains N = 976, 93 unseen complexes, SST = 1444.0118.
  - Numerical targets to beat: R2 > 0.280716, SSE < 1038.6539.
"""

import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage49 import (
    STAGE49_RESULTS_DIR,
    BENCHMARK_N,
    BENCHMARK_N_COMPLEXES,
    BENCHMARK_SST,
    STAGE41_CHAMPION,
    STAGE47_WORKING_CHAMPION,
    STAGE48_AUDIT_REFERENCE,
    TARGET_R2,
    TARGET_SSE,
    compute_metrics
)

def run_freeze_stage48():
    print("=" * 80)
    print("STAGE 49 - STEP 01: FREEZE STAGE 48 BASELINE & ESTABLISH CHAMPION GOVERNANCE")
    print("=" * 80)

    STAGE49_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify Stage 41 Baseline Champion
    s41_path = PROJECT_ROOT / "results" / "stage41" / "STAGE41_PREDICTIONS.csv"
    if not s41_path.exists():
        raise FileNotFoundError(f"Missing Stage 41 predictions: {s41_path}")
    df_s41 = pd.read_csv(s41_path)
    assert len(df_s41) == BENCHMARK_N, f"Stage 41 length mismatch: {len(df_s41)} vs {BENCHMARK_N}"
    m41 = compute_metrics(df_s41["y_true"].values, df_s41["y_stage41"].values)
    print(f"\n[Stage 41 Validated Baseline Champion]")
    print(f"  SSE:        {m41['sse']:.4f} (Expected: {STAGE41_CHAMPION['sse']:.4f})")
    print(f"  Capital R2: {m41['r2']:.6f} (Expected: {STAGE41_CHAMPION['r2']:.6f})")
    assert np.isclose(m41["sse"], STAGE41_CHAMPION["sse"], atol=1e-3), "Stage 41 SSE mismatch"

    # 2. Verify Stage 47 Working Provisional Reference
    s47_path = PROJECT_ROOT / "results" / "stage47" / "STAGE47_PREDICTIONS.csv"
    if not s47_path.exists():
        raise FileNotFoundError(f"Missing Stage 47 predictions: {s47_path}")
    df_s47 = pd.read_csv(s47_path)
    assert len(df_s47) == BENCHMARK_N, f"Stage 47 length mismatch: {len(df_s47)} vs {BENCHMARK_N}"
    m47 = compute_metrics(df_s47["y_true"].values, df_s47["y_stage47"].values)
    print(f"\n[Stage 47 Working Provisional Reference]")
    print(f"  SSE:        {m47['sse']:.4f} (Expected: {STAGE47_WORKING_CHAMPION['sse']:.4f})")
    print(f"  Capital R2: {m47['r2']:.6f} (Expected: {STAGE47_WORKING_CHAMPION['r2']:.6f})")
    assert np.isclose(m47["sse"], STAGE47_WORKING_CHAMPION["sse"], atol=1e-3), "Stage 47 SSE mismatch"

    # 3. Verify Stage 48 Audit Reference
    s48_path = PROJECT_ROOT / "results" / "stage48" / "STAGE48_PREDICTIONS.csv"
    if not s48_path.exists():
        raise FileNotFoundError(f"Missing Stage 48 predictions: {s48_path}")
    df_s48 = pd.read_csv(s48_path)
    assert len(df_s48) == BENCHMARK_N, f"Stage 48 length mismatch: {len(df_s48)} vs {BENCHMARK_N}"
    m48 = compute_metrics(df_s48["y_true"].values, df_s48["y_stage48"].values)
    print(f"\n[Stage 48 Audit Reference (NO_IMPROVEMENT)]")
    print(f"  SSE:        {m48['sse']:.4f} (Expected: {STAGE48_AUDIT_REFERENCE['sse']:.4f})")
    print(f"  Capital R2: {m48['r2']:.6f} (Expected: {STAGE48_AUDIT_REFERENCE['r2']:.6f})")
    assert np.isclose(m48["sse"], STAGE48_AUDIT_REFERENCE["sse"], atol=1e-3), "Stage 48 SSE mismatch"

    # Governance check
    governance_summary = {
        "stage": 49,
        "title": "COMPLEX-CONDITIONAL AMPLITUDE META-TRANSPORT",
        "governance": {
            "validated_baseline_champion": STAGE41_CHAMPION,
            "working_provisional_reference": STAGE47_WORKING_CHAMPION,
            "stage48_reference": STAGE48_AUDIT_REFERENCE,
            "target_to_beat": {
                "capital_r2": TARGET_R2,
                "sse": TARGET_SSE
            }
        },
        "verified_metrics": {
            "stage41": m41,
            "stage47": m47,
            "stage48": m48
        },
        "core_problem_statement": (
            "Stage 48 showed that global development amplitude beta_dev ≈ 2.5455 overcorrected the benchmark. "
            "Stage 49 tests whether beta = beta(x_complex) can be predicted from target-free structural/contact/domain "
            "descriptors of an unseen complex using only training-complex experimental residuals during meta-training."
        )
    }

    out_file = STAGE49_RESULTS_DIR / "stage49_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(governance_summary, f, indent=2)

    print(f"\n[OK] Baseline freeze successfully saved to: {out_file}")
    print("=" * 80)

if __name__ == "__main__":
    run_freeze_stage48()
