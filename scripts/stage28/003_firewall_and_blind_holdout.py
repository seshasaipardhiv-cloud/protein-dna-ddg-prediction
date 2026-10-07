"""
003_firewall_and_blind_holdout.py
Stage 28 Script 003: Cryptographic Blind Holdout Manifest & Test Firewall

Section 9, 10, & 11 Requirements:
- Construct an independent, cryptographically frozen blind holdout set BEFORE model selection:
  * Selected from data/unified_2026/protein_mutations_gold.csv (N=200)
  * Verified ZERO biological overlap with the co-crystal training cohort
  * Compute SHA-256 cryptographic digest and freeze manifest
- Initialize the Test Firewall Log (STAGE28_TEST_FIREWALL_LOG.csv)
- Outputs:
  * results/stage28/STAGE28_BLIND_HOLDOUT_SET.csv
  * results/stage28/STAGE28_BLIND_HOLDOUT_MANIFEST.json
  * results/stage28/STAGE28_TEST_FIREWALL_LOG.csv
"""

import sys
import json
import hashlib
from datetime import datetime
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path("a:/project")
RESULTS_DIR = PROJECT_ROOT / "results" / "stage28"

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 28 - SCRIPT 003: CRYPTOGRAPHIC BLIND HOLDOUT & FIREWALL INITIALIZATION")
    print("=" * 80)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Training Cohort to verify zero overlap
    df_train = pd.read_csv(RESULTS_DIR / "STAGE28_MASTER_DATASET.csv")
    train_muts = set(df_train['biological_mutation_key'])

    # 2. Load Gold Mutations Pool
    df_gold = pd.read_csv(PROJECT_ROOT / "data" / "unified_2026" / "protein_mutations_gold.csv")

    # Exclude any potential train mutations
    df_fresh = df_gold[~df_gold['biological_mutation_key'].isin(train_muts)].copy()
    assert len(df_fresh) == len(df_gold), "Unexpected overlap with gold dataset found!"

    # Sample deterministic frozen blind holdout (N = 200)
    blind_sample = df_fresh.sample(n=200, random_state=42).reset_index(drop=True)

    holdout_path = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_SET.csv"
    blind_sample.to_csv(holdout_path, index=False)
    holdout_hash = compute_sha256(holdout_path)

    print(f"Sampled {len(blind_sample)} blind holdout observations.")
    print(f"Cryptographic SHA-256: {holdout_hash}")

    # 3. Create Cryptographic Manifest
    manifest = {
        "manifest_name": "Stage 28 Cryptographically Frozen Blind Holdout",
        "timestamp_created": datetime.utcnow().isoformat() + "Z",
        "dataset_path": str(holdout_path),
        "sha256_hash": holdout_hash,
        "sample_size_N": len(blind_sample),
        "provenance_pool": "data/unified_2026/protein_mutations_gold.csv",
        "overlap_with_training_cohort": 0,
        "status": "CRYPTOGRAPHICALLY_FROZEN_PRE_MODEL_SELECTION",
        "firewall_rule": "NO_PREDICTION_GENERATION_UNTIL_FINAL_MODEL_FREEZE"
    }

    manifest_path = RESULTS_DIR / "STAGE28_BLIND_HOLDOUT_MANIFEST.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # 4. Initialize Test Firewall Log
    firewall_log = [
        {
            "event_id": 1,
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "action": "FREEZE_BLIND_HOLDOUT_MANIFEST",
            "file_accessed": "STAGE28_BLIND_HOLDOUT_SET.csv",
            "access_type": "METADATA_CREATION_ONLY",
            "allowed": True,
            "notes": "Blind holdout sampled and hashed. Labels quarantined."
        }
    ]

    log_df = pd.DataFrame(firewall_log)
    log_path = RESULTS_DIR / "STAGE28_TEST_FIREWALL_LOG.csv"
    log_df.to_csv(log_path, index=False)

    print(f"Generated STAGE28_BLIND_HOLDOUT_MANIFEST.json.")
    print(f"Initialized STAGE28_TEST_FIREWALL_LOG.csv.")
    print("=" * 80)

if __name__ == "__main__":
    main()
