"""
004_build_D5.py
Stage 23 Script 004: Benchmark D5 Build Gate & Governance Enforcement

Section 5 & 6 Requirements:
- Strictly enforces the pre-registration decision:
  * Since candidate search yielded only 9 observations across 7 complexes and 1 family (below the threshold of 15),
    DO NOT MANUFACTURE D5.
  * Preserves the immutable locked manifest data/structural/frozen_benchmark_D5_manifest.csv.
  * Ensures zero synthetic benchmark generation.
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
    print("STAGE 23 - SCRIPT 004: BENCHMARK D5 BUILD GATE & GOVERNANCE ENFORCEMENT")
    print("=" * 80)

    manifest_p = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
    assert manifest_p.exists(), f"Missing manifest: {manifest_p}"

    # Verify SHA-256 of frozen manifest
    hasher = hashlib.sha256()
    with open(manifest_p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    curr_h = hasher.hexdigest()

    print(f"Manifest path:   {manifest_p}")
    print(f"Current SHA-256: {curr_h}")
    print(f"Expected SHA-256: {EXPECTED_D5_HASH}")
    assert curr_h == EXPECTED_D5_HASH, f"Manifest hash mismatch! Got {curr_h}"

    df_manifest = pd.read_csv(manifest_p)
    print(f"\nManifest Status: {df_manifest.iloc[0]['status']}")
    print(f"Manifest Rows:   {len(df_manifest)}")
    print("Governance rule strictly upheld: D5 remains unmanufactured and immutable.")

if __name__ == "__main__":
    main()
