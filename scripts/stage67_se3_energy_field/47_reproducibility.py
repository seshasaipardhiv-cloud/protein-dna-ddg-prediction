"""
Stage 67 - Script 47: Artifact Reproducibility Verification
Calculates and records cryptographic SHA256 hashes for all required Stage 67 artifacts.
Outputs:
  results/stage67/STAGE67_REPRODUCIBILITY.json
"""
import os
import json
import hashlib

REQUIRED_ARTIFACTS = [
    "results/stage67/STAGE67_PREDICTIONS.csv",
    "results/stage67/STAGE67_RESULT.json",
    "results/stage67/STAGE67_RESULT.txt",
    "results/stage67/STAGE67_FROZEN_CONFIG.json",
    "results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage67/STAGE67_ENERGY_COMPONENTS.csv",
    "results/stage67/STAGE67_COMPLEX_ANALYSIS.csv",
    "results/stage67/STAGE67_HOLDOUT_RESULTS.csv",
    "results/stage67/STAGE67_BOOTSTRAP_RESULTS.csv",
    "results/stage67/STAGE67_NEGATIVE_CONTROLS.csv",
    "results/stage67/STAGE67_RANDOM_ORACLE.csv",
    "results/stage67/STAGE67_LEAKAGE_AUDIT.json"
]

def hash_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 67 - Step 47: Artifact Reproducibility Verification ===")

    manifest = {}
    for art in REQUIRED_ARTIFACTS:
        if os.path.exists(art):
            sha = hash_file(art)
            size = os.path.getsize(art)
            manifest[os.path.basename(art)] = {
                "path": art,
                "sha256": sha,
                "size_bytes": size
            }
            print(f"  {os.path.basename(art):35s}: {sha[:16]}... ({size} bytes)")
        else:
            print(f"  WARNING: Artifact missing: {art}")

    out_json = "results/stage67/STAGE67_REPRODUCIBILITY.json"
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  Saved reproducibility manifest ({len(manifest)} files) to {out_json}")

if __name__ == "__main__":
    main()
