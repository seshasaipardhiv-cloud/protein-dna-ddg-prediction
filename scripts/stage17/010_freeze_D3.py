"""
010_freeze_D3.py
Stage 17 Freeze Benchmark D3 Manifest & Compute SHA-256 Hash

Computes the immutable SHA-256 cryptographic hash of data/structural/frozen_benchmark_D3_manifest.csv
and saves it to reports/stage17_benchmark_D3_manifest.sha256.

Outputs:
- reports/stage17_benchmark_D3_manifest.sha256
"""

import hashlib
from pathlib import Path

def main():
    print("=" * 80)
    print("STAGE 17 - SCRIPT 010: FREEZE BENCHMARK D3 MANIFEST")
    print("=" * 80)

    manifest_p = Path("data/structural/frozen_benchmark_D3_manifest.csv")
    assert manifest_p.exists(), f"Error: {manifest_p} does not exist!"

    content = manifest_p.read_bytes()
    sha256_hash = hashlib.sha256(content).hexdigest()
    print(f"Benchmark D3 Manifest SHA-256: {sha256_hash}")

    out_p = Path("reports/stage17_benchmark_D3_manifest.sha256")
    with open(out_p, "w", encoding="utf-8") as f:
        f.write(f"{sha256_hash}  data/structural/frozen_benchmark_D3_manifest.csv\n")

    print(f"[FROZEN] Written SHA-256 hash to {out_p}")

if __name__ == '__main__':
    main()
