"""
Stage 55 - Step 01: Freeze Governance & Register Working Baseline
Freezes Stage 54 as the permanent working baseline:
  - Benchmark R^2 = 0.280815, SSE = 1038.5119, Pearson r = 0.5376
  - Establishes benchmark seal (BENCHMARK_ACCESS_ALLOWED = false)
Produces:
  - results/stage55/stage55_baseline_freeze.json
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage55 import (
    STAGE55_RESULTS_DIR, STAGE54_BASELINE,
    STAGE54_BENCH_R2, STAGE54_BENCH_SSE,
    BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    log_benchmark_access
)


def run_freeze_governance():
    print("=" * 80)
    print("STAGE 55 - STEP 01: FREEZE GOVERNANCE & REGISTER STAGE 54 BASELINE")
    print("=" * 80)

    STAGE55_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Verify frozen Stage 54 files exist
    s54_dir = PROJECT_ROOT / "results" / "stage54"
    required_s54_files = [
        "STAGE54_PREDICTIONS.csv",
        "STAGE54_FROZEN_CONFIG.json",
        "STAGE54_RESULT.json",
        "STAGE54_REPORT.md",
        "stage54_reproducibility.json",
        "stage54_leakage_audit.json"
    ]
    for fn in required_s54_files:
        fp = s54_dir / fn
        assert fp.exists(), f"Required Stage 54 file missing: {fp}"
        print(f"  Verified Stage 54 anchor file: {fn} ({fp.stat().st_size:,} bytes)")

    # 2. Record frozen baseline
    freeze_record = {
        "permanent_working_baseline": "STAGE54",
        "baseline_model": STAGE54_BASELINE,
        "target_r2_to_beat": STAGE54_BENCH_R2,
        "target_sse_to_beat": STAGE54_BENCH_SSE,
        "benchmark_constants": {
            "n_mutations": BENCHMARK_N,
            "n_complexes": BENCHMARK_N_COMPLEXES,
            "sst": BENCHMARK_SST
        },
        "governance_rule": "All candidate improvements must be evaluated strictly against Stage 54.",
        "benchmark_seal": "BENCHMARK_ACCESS_ALLOWED = false"
    }

    out_file = STAGE55_RESULTS_DIR / "stage55_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_record, f, indent=2)
    print(f"\nSaved baseline freeze record to {out_file}")

    # 3. Log sealed benchmark status
    log_benchmark_access(
        step_name="01_freeze_governance",
        allowed=True,
        details={"status": "BENCHMARK_SEALED", "access_allowed": False}
    )

    print("Stage 54 baseline successfully registered and frozen.")
    print(f"  Baseline R^2: {STAGE54_BENCH_R2:.6f}")
    print(f"  Baseline SSE: {STAGE54_BENCH_SSE:.4f}")
    print(f"  Benchmark Seal: ENFORCED")


if __name__ == "__main__":
    run_freeze_governance()
