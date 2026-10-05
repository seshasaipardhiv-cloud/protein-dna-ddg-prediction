"""
011_freeze_D2.py
Stage 16 Benchmark D2 Freezing & Integrity Validation

Computes and records the SHA-256 hash of the Benchmark D2 manifest.
Validates all immutability constraints.
"""

import os
import sys
import hashlib
from pathlib import Path
import pandas as pd

def compute_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 16 - SCRIPT 011: FREEZE BENCHMARK D2")
    print("=" * 80)

    manifest_p = Path("data/structural/frozen_benchmark_D2_manifest.csv")
    if not manifest_p.exists():
        print(f"[ERROR] {manifest_p} not found!")
        sys.exit(1)

    df_d2 = pd.read_csv(manifest_p)
    assert len(df_d2) == 17, f"Expected 17 rows in D2, found {len(df_d2)}"
    assert df_d2['WT_PDB'].nunique() == 10, f"Expected 10 unique WT PDBs, found {df_d2['WT_PDB'].nunique()}"

    d2_hash = compute_sha256(manifest_p)
    print(f"Benchmark D2 Manifest Rows: {len(df_d2)}")
    print(f"Benchmark D2 SHA-256: {d2_hash}")

    # Record frozen metadata
    meta_p = Path("data/structural/frozen_benchmark_D2_meta.json")
    import json
    meta = {
        'manifest_path': str(manifest_p),
        'row_count': len(df_d2),
        'unique_complexes': int(df_d2['WT_PDB'].nunique()),
        'sha256': d2_hash,
        'frozen_stage': 'Stage 16',
        'selection_criteria': 'Sequence-unseen < 30% identity to training pool, no mutation overlap, no structure overlap'
    }
    with open(meta_p, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVED] {meta_p}")
    print("[PASS] Benchmark D2 is officially frozen.")

if __name__ == "__main__":
    main()
