"""
Stage 68 - Script 50: Cryptographic Reproducibility Manifest
Computes SHA256 hashes of all pipeline scripts, configs, and benchmark outputs.
Outputs:
  results/stage68/STAGE68_REPRODUCIBILITY.json
"""
import hashlib
import json
import os

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 68 - Step 50: Cryptographic Reproducibility Manifest ===")
    
    script_dir = "scripts/stage68_evidence_graph_bayesian_field"
    results_dir = "results/stage68"
    
    manifest = {
        "stage": 68,
        "scripts": {},
        "artifacts": {}
    }
    
    # Hash all scripts
    for fname in sorted(os.listdir(script_dir)):
        if fname.endswith(".py"):
            fpath = os.path.join(script_dir, fname)
            manifest["scripts"][fname] = compute_sha256(fpath)
            
    # Hash all key result artifacts
    for fname in sorted(os.listdir(results_dir)):
        if fname.startswith("STAGE68_"):
            fpath = os.path.join(results_dir, fname)
            manifest["artifacts"][fname] = compute_sha256(fpath)
            
    out_json = os.path.join(results_dir, "STAGE68_REPRODUCIBILITY.json")
    with open(out_json, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"  Hashed {len(manifest['scripts'])} scripts and {len(manifest['artifacts'])} artifacts.")
    print(f"  Saved manifest to {out_json}")

if __name__ == "__main__":
    main()
