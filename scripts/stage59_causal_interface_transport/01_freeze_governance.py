"""
Stage 59 — Step 01: Governance & Baseline Assertion.
Enforces:
  1. Permanent frozen baseline is Stage 57 (Capital R² = 0.281882, SSE = 1036.9702).
  2. Stage 58 was NO_IMPROVEMENT; Stage 57 remains the sole champion to beat.
  3. Strict isolation of benchmark data: BENCHMARK_ACCESS_ALLOWED = False.
Outputs stage59_governance.json.
"""
import json
from pathlib import Path
from datetime import datetime, timezone

SCRIPTS_DIR = Path("scripts/stage59_causal_interface_transport")
RESULTS_DIR = Path("results/stage59")

SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Load Stage 57 frozen config and result to verify baseline
s57_cfg_path = Path("results/stage57/STAGE57_FROZEN_CONFIG.json")
s57_res_path = Path("results/stage57/STAGE57_RESULT.json")

assert s57_cfg_path.exists(), "CRITICAL: Stage 57 frozen config missing!"
assert s57_res_path.exists(), "CRITICAL: Stage 57 result missing!"

with open(s57_cfg_path) as f:
    s57_cfg = json.load(f)

with open(s57_res_path) as f:
    s57_res = json.load(f)

# Baseline metrics strictly from Stage 57
BASELINE_R2  = float(s57_res["benchmark_metrics"]["r2_stage57"])
BASELINE_SSE = float(s57_res["benchmark_metrics"]["sse_stage57"])
SST          = float(s57_cfg["sst"])
N_BENCHMARK  = int(s57_res["benchmark_metrics"]["n_benchmark"])

assert abs(BASELINE_R2 - 0.281882) < 1e-4, f"Baseline R² mismatch: {BASELINE_R2}"
assert abs(BASELINE_SSE - 1036.9702) < 1e-2, f"Baseline SSE mismatch: {BASELINE_SSE}"
assert N_BENCHMARK == 976, f"Baseline N mismatch: {N_BENCHMARK}"

governance_data = {
    "stage": 59,
    "hypothesis": "Causal Interface-Microenvironment Transport + Difference-in-Differences Mutation Effect Field",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "permanent_baseline": {
        "stage": 57,
        "capital_r2": BASELINE_R2,
        "sse": BASELINE_SSE,
        "sst": SST,
        "n_benchmark": N_BENCHMARK,
        "active_benchmark_mutations": 4,
        "active_benchmark_fraction": 4 / 976
    },
    "stage58_status": "COMPLETED_NEGATIVE_EXPERIMENT (NO_IMPROVEMENT, 0 benchmark modifications, Stage 57 preserved exactly)",
    "benchmark_access_allowed": False,
    "rules": {
        "rule_1": "Stage 57 is the only baseline to beat (R² > 0.281882, SSE < 1036.9702).",
        "rule_2": "Stage 57 active corrections are 100% frozen and protected by default.",
        "rule_3": "Benchmark evaluation happens strictly once under sealed access control.",
        "rule_4": "All scalers, prototypes, propensity, and outcome models fit inside training folds.",
        "rule_5": "Capital R² only: 1 - SSE / 1444.0118.",
        "rule_6": "If Stage 59 does not beat Stage 57, report NO_IMPROVEMENT."
    }
}

out_path = RESULTS_DIR / "stage59_governance.json"
with open(out_path, "w") as f:
    json.dump(governance_data, f, indent=2)

print("=" * 80)
print("STAGE 59 — GOVERNANCE INITIALIZED")
print("=" * 80)
print(f"Permanent Baseline : Stage 57")
print(f"Target to Beat     : Capital R² > {BASELINE_R2:.6f}, SSE < {BASELINE_SSE:.4f}")
print(f"Benchmark Access   : LOCKED (BENCHMARK_ACCESS_ALLOWED = False)")
print(f"Written Governance → {out_path}")
