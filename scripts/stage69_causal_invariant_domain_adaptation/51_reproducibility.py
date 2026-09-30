"""
Stage 69 - Script 51: Cryptographic Reproducibility Manifest
Computes SHA-256 hashes of all pipeline scripts, intermediate representations,
and final benchmark artifacts to guarantee full reproducibility.
Outputs:
  results/stage69/STAGE69_REPRODUCIBILITY.json
"""
import hashlib
import json
import os
import glob
import pandas as pd

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=== Stage 69 - Step 51: Cryptographic Reproducibility Manifest ===")
    
    script_dir = "scripts/stage69_causal_invariant_domain_adaptation"
    results_dir = "results/stage69"
    
    script_files = sorted(glob.glob(os.path.join(script_dir, "*.py")))
    result_files = sorted(glob.glob(os.path.join(results_dir, "*.*")))
    
    scripts_manifest = {}
    for sf in script_files:
        scripts_manifest[os.path.basename(sf)] = sha256_file(sf)
        
    results_manifest = {}
    for rf in result_files:
        if os.path.basename(rf) == "STAGE69_REPRODUCIBILITY.json":
            continue
        results_manifest[os.path.basename(rf)] = {
            "sha256": sha256_file(rf),
            "size_bytes": os.path.getsize(rf)
        }
        
    manifest = {
        "stage": 69,
        "title": "Causal Invariant Mutation Law + Domain-Randomized Structural Foundation + Unlabeled Test-Domain Adaptation",
        "generated_timestamp": pd.Timestamp.now().isoformat(),
        "n_pipeline_scripts": len(scripts_manifest),
        "scripts_sha256": scripts_manifest,
        "n_artifacts": len(results_manifest),
        "artifacts": results_manifest
    }
    
    out_json = os.path.join(results_dir, "STAGE69_REPRODUCIBILITY.json")
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"  Hashed {len(scripts_manifest)} pipeline scripts.")
    print(f"  Hashed {len(results_manifest)} intermediate representations and output artifacts.")
    print(f"  Saved reproducibility manifest to {out_json}")

if __name__ == "__main__":
    main()
