"""
Stage 63 - Script 37: Reproducibility Manifest
Computes SHA-256 hashes of all pipeline scripts, configurations, and generated results
to ensure complete bitwise auditability and reproducibility.
"""

import os
import json
import hashlib

def sha256_file(filepath):
    hasher = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def main():
    print("=== Stage 63 - Step 37: Reproducibility Manifest ===")
    
    script_dir = "scripts/stage63_cross_complex_energy_landscape"
    results_dir = "results/stage63"
    
    manifest = {
        "stage": 63,
        "scripts": {},
        "results": {}
    }
    
    if os.path.exists(script_dir):
        for fname in sorted(os.listdir(script_dir)):
            if fname.endswith(".py"):
                fpath = os.path.join(script_dir, fname)
                manifest["scripts"][fname] = sha256_file(fpath)
                
    if os.path.exists(results_dir):
        for fname in sorted(os.listdir(results_dir)):
            if fname.endswith((".csv", ".json", ".txt", ".npz", ".parquet", ".npy")) and fname != "stage63_reproducibility.json":
                fpath = os.path.join(results_dir, fname)
                manifest["results"][fname] = sha256_file(fpath)
                
    out_path = "results/stage63/stage63_reproducibility.json"
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"Hashed {len(manifest['scripts'])} scripts and {len(manifest['results'])} result files.")
    print(f"Saved reproducibility manifest to {out_path}")

if __name__ == "__main__":
    main()
