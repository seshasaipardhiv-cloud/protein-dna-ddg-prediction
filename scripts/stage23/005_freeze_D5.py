"""
005_freeze_D5.py
Stage 23 Script 005: Benchmark D5 Immutability Freeze & Audit Report

Section 6 Requirements:
- Calculate SHA-256 hash of frozen_benchmark_D5_manifest.csv
- Create:
  * reports/stage23_D5_sha256.txt
  * reports/stage23_D5_validation.md
"""

import os
import sys
import hashlib
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
EXPECTED_D5_HASH = "9571f096c14e4edc4d4a387062535385d9a0508570a7b0dd25002988037ffeea"

def main():
    print("=" * 80)
    print("STAGE 23 - SCRIPT 005: BENCHMARK D5 IMMUTABILITY FREEZE & SHA-256 AUDIT")
    print("=" * 80)

    manifest_p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    assert manifest_p.exists(), f"Missing manifest: {manifest_p}"

    hasher = hashlib.sha256()
    with open(manifest_p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    curr_h = hasher.hexdigest()

    assert curr_h == EXPECTED_D5_HASH, f"Hash mismatch: {curr_h} vs {EXPECTED_D5_HASH}"
    print(f"Verified Frozen D5 SHA-256: {curr_h}")

    # Write reports/stage23_D5_sha256.txt
    sha_txt_p = PROJECT_ROOT / "reports" / "stage23_D5_sha256.txt"
    sha_txt_p.write_text(f"{curr_h}  data/structural/frozen_benchmark_D5_manifest.csv\nstatus: DO_NOT_MANUFACTURE\n", encoding='utf-8')
    print(f"[SAVED] {sha_txt_p}")

    # Write reports/stage23_D5_validation.md
    val_md_p = PROJECT_ROOT / "reports" / "stage23_D5_validation.md"
    content = f"""# Stage 23: Benchmark D5 Immutability and Validation Protocol Report

## 1. Benchmark D5 Integrity & Hash Verification

- **Manifest File:** `data/structural/frozen_benchmark_D5_manifest.csv`
- **SHA-256 Hash:** `{curr_h}`
- **Pre-Registered Governance Status:** `DO_NOT_MANUFACTURE`
- **Candidate Discovery Audit:** Search across structural repositories yielded only 9 independent experimental pairs across 7 complexes and 1 sequence family, falling short of the required threshold ($\\ge 15$ events across $\\ge 10$ complexes and $\\ge 8$ families).
- **Epistemic Enforcement:** In strict compliance with Section 5, Benchmark D5 is NOT manufactured. Zero synthetic or homology observations were added.

## 2. Validation Execution Protocol

Because an independent external D5 benchmark of sufficient statistical power cannot be legitimately constructed from available public crystal structures without compromising independence:
1. **Blind Internal Validation:** We conduct rigorous nested grouped cross-validation with untouched outer complex and family holdouts.
2. **Historical D4 Reference:** Benchmark D4 ($N=20$) is reported as a retrospective frozen reference only.
3. **Core Model Comparison:** Models V0, G4, H5, and R3 are compared across strict family-held-out and complex-held-out outer test partitions.
"""
    val_md_p.write_text(content, encoding='utf-8')
    print(f"[SAVED] {val_md_p}")

if __name__ == "__main__":
    main()
