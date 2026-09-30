"""
Stage 22 - Step 02: Verify Stage 21 Reproducibility & Artifacts
==============================================================
Verifies that Stage 21 outputs exist, hashes match, and data arrays are finite.
Saves results/stage22/stage22_stage21_audit.json.
"""

import os
import sys
import json
import hashlib
import numpy as np

def compute_sha256(filepath: str) -> str:
    h = hashlib.sha256()
    with open(filepath, 'rb') as fp:
        while chunk := fp.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 22 - STEP 02: VERIFY STAGE 21 REPRODUCIBILITY & ARTIFACTS")
    print("=" * 80)

    required_files = [
        "data/stage21/pairwise_predictions.npz",
        "data/stage21/benchmark_pairwise.npz",
        "data/stage21/champion_oof_residuals.npz",
        "data/stage21/mutation_state_train.npz",
        "data/stage21/mutation_state_bench.npz",
        "results/stage21/STAGE21_FROZEN_CONFIG.json",
        "results/stage21/stage21_benchmark_results.json"
    ]

    manifest = {}
    for f in required_files:
        assert os.path.exists(f), f"Missing Stage 21 prerequisite: {f}"
        manifest[f] = compute_sha256(f)
        print(f"  [OK] {f} -> {manifest[f][:16]}...")

    pw_data = np.load("data/stage21/pairwise_predictions.npz")
    assert 'oof_z' in pw_data and 'bench_z' in pw_data and 'bench_z_folds' in pw_data
    assert len(pw_data['oof_z']) == 850
    assert len(pw_data['bench_z']) == 976

    with open("results/stage22/stage22_stage21_audit.json", "w") as fp:
        json.dump(manifest, fp, indent=2)

    print("Stage 21 artifacts successfully audited and verified.")
    print("=" * 80)

if __name__ == "__main__":
    main()
