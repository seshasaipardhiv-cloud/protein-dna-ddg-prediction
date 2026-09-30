"""
Stage 52 - Step 01: Freeze Governance & Benchmark Sealing
Verifies baseline scoreboard, initializes BENCHMARK_ACCESS_LOG.json,
and permanently seals the frozen benchmark.
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.stage52 import (
    STAGE52_RESULTS_DIR, BENCHMARK_N, BENCHMARK_N_COMPLEXES, BENCHMARK_SST,
    TRAINING_N, TRAINING_N_COMPLEXES, STAGE41_CHAMPION, STAGE47_WORKING_CHAMPION,
    HISTORICAL_REFERENCES, TARGET_R2, TARGET_SSE, log_benchmark_access
)


def run_freeze_governance():
    print("=" * 80)
    print("STAGE 52 - STEP 01: FREEZE GOVERNANCE & BENCHMARK SEALING")
    print("=" * 80)

    STAGE52_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Initialize Benchmark Access Log (reset=True for clean run)
    log_benchmark_access(
        script_name="01_freeze_governance.py",
        purpose="Governance freeze & benchmark sealing. Access is strictly forbidden until Step 20.",
        allowed=False,
        details={"status": "SEALED", "gate_enforced": True},
        reset=True
    )
    print("  [SUCCESS] Benchmark Access Log initialized and sealed.")

    # 2. Build Governance Record
    freeze_record = {
        "stage": "Stage52",
        "title": "OOF Residual Signal Census + Orthogonal Multi-Expert Stack",
        "benchmark_contract": {
            "N": BENCHMARK_N,
            "complexes": BENCHMARK_N_COMPLEXES,
            "SST": BENCHMARK_SST,
            "formula": "Capital R2 = 1 - SSE / 1444.0118",
            "sealed": True
        },
        "development_pool": {
            "N": TRAINING_N,
            "complexes": TRAINING_N_COMPLEXES
        },
        "permanent_validated_champion": STAGE41_CHAMPION,
        "provisional_champion": STAGE47_WORKING_CHAMPION,
        "historical_references": HISTORICAL_REFERENCES,
        "targets_to_beat": {
            "target_r2": TARGET_R2,
            "target_sse": TARGET_SSE
        },
        "rules": [
            "Benchmark remains sealed during all feature exploration, model selection, and hyperparameter tuning.",
            "Stage 47 final benchmark-tuned predictions may NOT be used as training features.",
            "All candidate expert residuals must be strictly out-of-fold (PDB GroupKFold).",
            "Single model configuration must be pre-registered and hashed in STAGE52_FROZEN_CONFIG.json before benchmark access."
        ]
    }

    out_file = STAGE52_RESULTS_DIR / "stage52_baseline_freeze.json"
    with open(out_file, "w") as f:
        json.dump(freeze_record, f, indent=2)

    print(f"  [SAVED] {out_file}")
    print(f"  Permanent Validated Champion: {STAGE41_CHAMPION['name']} (R2={STAGE41_CHAMPION['r2']}, SSE={STAGE41_CHAMPION['sse']})")
    print(f"  Provisional Reference:        {STAGE47_WORKING_CHAMPION['name']} (R2={STAGE47_WORKING_CHAMPION['r2']}, SSE={STAGE47_WORKING_CHAMPION['sse']})")
    print(f"  Target to beat:              R2 > {TARGET_R2}, SSE < {TARGET_SSE}")
    print("=" * 80)


if __name__ == "__main__":
    run_freeze_governance()
