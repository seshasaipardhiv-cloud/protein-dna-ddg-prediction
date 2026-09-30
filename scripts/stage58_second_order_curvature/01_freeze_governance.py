"""
Stage 58 — Step 01: Freeze Governance & Baseline Assertion.
Treats Stage 57 as the immutable frozen working baseline.
Enforces strict benchmark isolation (BENCHMARK_ACCESS_ALLOWED = False).
"""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

OUT = Path("results/stage58")
OUT.mkdir(parents=True, exist_ok=True)
STAGE57_DIR = Path("results/stage57")

# ── 1. Assert Stage 57 Artifacts Exist ─────────────────────────────────────────
REQUIRED_S57_FILES = [
    "STAGE57_PREDICTIONS.csv",
    "STAGE57_FROZEN_CONFIG.json",
    "STAGE57_RESULT.json",
    "STAGE57_REPORT.md",
    "stage57_reproducibility.json",
    "stage57_leakage_audit.json",
]

s57_hashes = {}
for fname in REQUIRED_S57_FILES:
    fpath = STAGE57_DIR / fname
    assert fpath.exists(), f"CRITICAL: Missing Stage 57 baseline artifact: {fpath}"
    with open(fpath, "rb") as f:
        s57_hashes[fname] = hashlib.sha256(f.read()).hexdigest()
    print(f"Verified Stage 57 artifact: {fname} (SHA256: {s57_hashes[fname][:12]}...)")

# ── 2. Load & Validate Stage 57 Baseline Metrics ──────────────────────────────
with open(STAGE57_DIR / "STAGE57_RESULT.json") as f:
    s57_res = json.load(f)

BASELINE_STAGE = 57
BASELINE_R2    = float(s57_res["benchmark_metrics"]["r2_stage57"])
BASELINE_SSE   = float(s57_res["benchmark_metrics"]["sse_stage57"])
SST            = 1444.0118

assert abs(BASELINE_R2 - 0.281882) < 1e-4, f"Baseline R2 mismatch: {BASELINE_R2} vs 0.281882"
assert abs(BASELINE_SSE - 1036.9702) < 1e-2, f"Baseline SSE mismatch: {BASELINE_SSE} vs 1036.9702"

print(f"\nBaseline Stage 57 Locked:")
print(f"  Capital R² : {BASELINE_R2:.6f}")
print(f"  SSE        : {BASELINE_SSE:.4f}")
print(f"  SST        : {SST:.4f}")

# ── 3. Establish Stage 58 Governance ───────────────────────────────────────────
gov = {
    "stage": 58,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "baseline_stage": BASELINE_STAGE,
    "baseline_r2": BASELINE_R2,
    "baseline_sse": BASELINE_SSE,
    "sst": SST,
    "benchmark_access_allowed": False,
    "benchmark_evaluated": False,
    "historical_selection_allowed": False,
    "stage57_artifact_hashes": s57_hashes,
    "rules": [
        "Stage 57 is completely frozen — additive second-order correction c_extra only",
        "Strict OOF development residual: e57 = y_true - y_hat_57_OOF",
        "Target for curvature: r_H = e57 - c_J (residual after first-order transport)",
        "Low-rank and sparse Hessian tensor H(q) conditioned on local environment",
        "Cross-complex triplets for second-difference validation",
        "Orthogonalization against Stage 57 signals within training folds",
        "Preserve Stage 57 active corrections",
        "Decision-theoretic utility safety (U_safe > 0)",
        "Zero-correction safety: c_extra = 0 is acceptable",
        "Benchmark evaluated exactly once after freeze",
        "Capital R2 only: 1 - SSE/1444.0118"
    ]
}

out_path = OUT / "stage58_governance.json"
with open(out_path, "w") as f:
    json.dump(gov, f, indent=2)

print(f"\nWritten governance record → {out_path}")
print("BENCHMARK_ACCESS_ALLOWED = False (Strictly Enforced)")
