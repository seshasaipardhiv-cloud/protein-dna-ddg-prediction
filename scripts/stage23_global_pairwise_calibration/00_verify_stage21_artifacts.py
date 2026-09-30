"""
Stage 23 - Step 00: Verify Stage 21 Artifacts
=============================================
Verifies existence and integrity of key Stage 21 artifacts:
  - data/stage21/pairwise_predictions.npz
  - data/stage21/champion_oof_residuals.npz
  - data/stage21/benchmark_champion.npz
  - data/stage21/benchmark_corrections.npz
  - results/stage21/STAGE21_RESULT.txt
"""

import os
import sys
import hashlib
import json

def get_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()

def main():
    print("=" * 80)
    print("STAGE 23 - STEP 00: VERIFY STAGE 21 ARTIFACTS")
    print("=" * 80)

    required_files = [
        "data/stage21/pairwise_predictions.npz",
        "data/stage21/champion_oof_residuals.npz",
        "data/stage21/benchmark_champion.npz",
        "data/stage21/benchmark_corrections.npz",
        "results/stage21/STAGE21_RESULT.txt"
    ]

    hashes = {}
    for f in required_files:
        assert os.path.exists(f), f"Required Stage 21 artifact missing: {f}"
        h = get_sha256(f)
        hashes[f] = h
        print(f"  [OK] {f} (SHA256: {h[:16]}...)")

    os.makedirs("results/stage23", exist_ok=True)
    with open("results/stage23/stage21_verified_artifacts.json", "w") as fp:
        json.dump(hashes, fp, indent=2)

    print("\nStage 21 artifacts successfully verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
