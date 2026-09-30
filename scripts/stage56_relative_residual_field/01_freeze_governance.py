"""
Stage 56 — Step 01: Freeze governance baseline (Stage 55).
Records and verifies the Stage 55 baseline metrics that Stage 56 must beat.
"""
import json
import hashlib
import os
from pathlib import Path

OUT = Path("results/stage56")
OUT.mkdir(parents=True, exist_ok=True)

# ── Stage 55 frozen values ────────────────────────────────────────────────────
STAGE55_R2  = 0.2809133622992993
STAGE55_SSE = 1038.3695900621367
SST         = 1444.0118

GOVERNANCE = {
    "stage": 56,
    "permanent_baseline": "STAGE55",
    "baseline_r2":  STAGE55_R2,
    "baseline_sse": STAGE55_SSE,
    "sst": SST,
    "target_r2":  f"> {STAGE55_R2}",
    "target_sse": f"< {STAGE55_SSE}",
    "benchmark_access_allowed": False,
    "stage55_predictions_path": "results/stage55/STAGE55_PREDICTIONS.csv",
    "stage55_frozen_config":    "results/stage55/STAGE55_FROZEN_CONFIG.json",
    "stage55_result":           "results/stage55/STAGE55_RESULT.json",
    "stage55_oof_policy":       "results/stage55/stage55_oof_policy.csv",
    "stage55_oof_residuals":    "results/stage55/stage55_oof_residuals.csv",
    "absolute_rules": [
        "Stage 55 is the only baseline to beat.",
        "Stage 55 is completely frozen.",
        "Never optimize against the benchmark.",
        "Never access benchmark labels before freeze.",
        "Never use in-sample residuals.",
        "Never use same-PDB validation information.",
        "Center residuals using leave-one-out centering.",
        "Learn relative mutation effects, not just raw residuals.",
        "Pairwise training must be PDB-grouped.",
        "Complex identity must not be a shortcut.",
        "Complex fingerprints via leave-complex-out validation only.",
        "Orthogonalize signals within folds.",
        "No unconstrained correction coefficients.",
        "No giant ensemble of historical stages.",
        "Preserve abstention.",
        "Require cross-complex support.",
        "Require relational stability.",
        "Run target-permutation and pairwise placebo tests.",
        "Benchmark evaluated exactly once.",
        "Capital R2 only.",
        "If Stage56 does not beat Stage55, report NO_IMPROVEMENT.",
    ],
}

# Hash the governance document
gov_str = json.dumps(GOVERNANCE, sort_keys=True)
gov_hash = hashlib.sha256(gov_str.encode()).hexdigest()
GOVERNANCE["governance_sha256"] = gov_hash

out_path = OUT / "stage56_governance.json"
with open(out_path, "w") as f:
    json.dump(GOVERNANCE, f, indent=2)

print("=" * 70)
print("STAGE 56 — GOVERNANCE FREEZE")
print("=" * 70)
print(f"Permanent baseline : Stage 55")
print(f"Baseline R²        : {STAGE55_R2:.6f}")
print(f"Baseline SSE       : {STAGE55_SSE:.4f}")
print(f"Target R²          : > {STAGE55_R2:.6f}")
print(f"Target SSE         : < {STAGE55_SSE:.4f}")
print(f"Benchmark access   : SEALED")
print(f"Governance hash    : {gov_hash[:16]}...")
print(f"Written → {out_path}")
