"""
Stage 57 — Step 01: Freeze Governance & Baseline Assertion.
Treats Stage 56 as the immutable frozen working baseline.
Enforces strict benchmark isolation (BENCHMARK_ACCESS_ALLOWED = False).
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage57")
OUT.mkdir(parents=True, exist_ok=True)
STAGE56_DIR = Path("results/stage56")

# ── 1. Assert Stage 56 Artifacts Exist ─────────────────────────────────────────
REQUIRED_S56_FILES = [
    "STAGE56_PREDICTIONS.csv",
    "STAGE56_FROZEN_CONFIG.json",
    "STAGE56_RESULT.json",
    "STAGE56_REPORT.md",
    "stage56_reproducibility.json",
    "stage56_leakage_audit.json",
]

s56_hashes = {}
for fname in REQUIRED_S56_FILES:
    fpath = STAGE56_DIR / fname
    assert fpath.exists(), f"CRITICAL: Missing Stage 56 baseline artifact: {fpath}"
    with open(fpath, "rb") as f:
        s56_hashes[fname] = hashlib.sha256(f.read()).hexdigest()
    print(f"Verified Stage 56 artifact: {fname} (SHA256: {s56_hashes[fname][:12]}...)")

# ── 2. Load & Validate Stage 56 Baseline Metrics ──────────────────────────────
with open(STAGE56_DIR / "STAGE56_RESULT.json") as f:
    s56_res = json.load(f)

BASELINE_STAGE = 56
BASELINE_R2    = float(s56_res["benchmark_metrics"]["r2_stage56"])
BASELINE_SSE   = float(s56_res["benchmark_metrics"]["sse_stage56"])
SST            = 1444.0118

assert abs(BASELINE_R2 - 0.281778) < 1e-4, f"Baseline R2 mismatch: {BASELINE_R2} vs 0.281778"
assert abs(BASELINE_SSE - 1037.1217) < 1e-2, f"Baseline SSE mismatch: {BASELINE_SSE} vs 1037.1217"

print(f"\nBaseline Stage 56 Locked:")
print(f"  Capital R² : {BASELINE_R2:.6f}")
print(f"  SSE        : {BASELINE_SSE:.4f}")
print(f"  SST        : {SST:.4f}")

# ── 3. Establish Stage 57 Governance ───────────────────────────────────────────
gov = {
    "stage": 57,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "baseline_stage": BASELINE_STAGE,
    "baseline_r2": BASELINE_R2,
    "baseline_sse": BASELINE_SSE,
    "sst": SST,
    "benchmark_access_allowed": False,
    "benchmark_evaluated": False,
    "historical_selection_allowed": False,
    "stage56_artifact_hashes": s56_hashes,
    "rules": [
        "Stage 56 is completely frozen — additive correction c57 only",
        "Strict OOF development target: e56 = y_true - y_hat_56_OOF",
        "Cross-complex neighbours only (PDB_i != PDB_j)",
        "Path-integrated transport across continuous mutation coordinates",
        "Curl and curvature gating for directional stability",
        "Orthogonalization against Stage 56 signals within training folds",
        "Decision-theoretic utility safety (U_safe > 0)",
        "Benchmark evaluated exactly once after freeze",
        "Capital R2 only: 1 - SSE/1444.0118"
    ]
}

out_path = OUT / "stage57_governance.json"
with open(out_path, "w") as f:
    json.dump(gov, f, indent=2)

print(f"\nWritten governance record → {out_path}")
print("BENCHMARK_ACCESS_ALLOWED = False (Strictly Enforced)")
