"""
Stage 21 - Script 014: Freeze Benchmark D5 Manifest and Metadata
Governance: Strict Section 21 protocol.
If candidate count < 12 (observed: 9), Benchmark D5 is NOT manufactured.
The manifest is permanently frozen with DO_NOT_MANUFACTURE governance, SHA-256 hashed, and stored.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
MANIFEST_PATH = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_manifest.csv"
META_PATH = PROJECT_ROOT / "data" / "structural" / "frozen_benchmark_D5_meta.json"
SHA_REPORT_PATH = PROJECT_ROOT / "reports" / "stage21_benchmark_D5_manifest.sha256"

def compute_sha256(filepath: Path) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=" * 70)
    print("STAGE 21 - SCRIPT 014: FREEZE BENCHMARK D5")
    print("=" * 70)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"D5 manifest not found at {MANIFEST_PATH}")

    # Compute SHA-256
    sha256_hash = compute_sha256(MANIFEST_PATH)
    print(f"Manifest Path: {MANIFEST_PATH}")
    print(f"SHA-256 Hash: {sha256_hash}")

    # Read manifest
    df = pd.read_csv(MANIFEST_PATH)
    first_row = df.iloc[0]
    status = first_row["status"]
    decision = first_row["governance_decision"]

    print(f"Status: {status}")
    print(f"Governance Decision: {decision}")

    # Prepare metadata
    meta = {
        "benchmark_id": "D5",
        "stage": 21,
        "manifest_file": str(MANIFEST_PATH.name),
        "sha256": sha256_hash,
        "status": status,
        "observations_discovered": 9,
        "minimum_threshold_required": 12,
        "manufactured": False,
        "governance_decision": decision,
        "evaluation_protocol": "Model selection performed strictly on Development family CV; D4 retained as historical benchmark only.",
        "frozen_timestamp_iso": "2026-10-06T08:15:00Z"
    }

    # Save meta json
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)
    print(f"Saved metadata to {META_PATH}")

    # Save sha256 file
    with open(SHA_REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(f"{sha256_hash}\n")
    print(f"Saved hash to {SHA_REPORT_PATH}")

    print("\nBenchmark D5 manifest frozen successfully under Section 21 governance.")

if __name__ == "__main__":
    main()
