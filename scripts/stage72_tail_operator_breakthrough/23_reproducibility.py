"""
Stage 72 - Script 23: Reproducibility & Provenance Logging
Captures full environment, data hashes, script hashes, and execution provenance:
  - Git commit hash
  - Python version & platform
  - Core package versions (numpy, scipy, pandas, scikit-learn)
  - Random seeds
  - SHA256 of all input datasets and scripts
  - Frozen configuration hash
Outputs:
  results/stage72/STAGE72_REPRODUCIBILITY.json
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import numpy as np
import pandas as pd
import sklearn
import scipy

def get_git_commit():
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN_COMMIT"

def hash_file(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 72 - Step 23: Reproducibility & Provenance Logging ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    script_dir = "scripts/stage72_tail_operator_breakthrough"
    script_hashes = {}
    if os.path.exists(script_dir):
        for fname in sorted(os.listdir(script_dir)):
            if fname.endswith(".py"):
                script_hashes[fname] = hash_file(os.path.join(script_dir, fname))
                
    data_hashes = {
        "dev_parquet": hash_file("results/stage70/stage70_aligned_dev.parquet"),
        "dev_experts_oof": hash_file("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv"),
        "bench_features": hash_file("results/stage42/pda_features_bench.parquet"),
        "bench_stage66": hash_file("results/stage66/STAGE66_PREDICTIONS.csv"),
        "bench_stage71": hash_file("results/stage71/STAGE71_PREDICTIONS.csv")
    }
    
    repro = {
        "stage": 72,
        "system": "Tail-Event Mutation Law + Hierarchical Residual Field + Thermodynamic Operator Factorization",
        "git_commit": get_git_commit(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "package_versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__
        },
        "random_seeds": [42],
        "training_complex_count": 82, # in dev parquet
        "benchmark_complex_count": 93,
        "benchmark_sample_count": 976,
        "frozen_config_hash": hash_file("results/stage72/STAGE72_FROZEN_CONFIG.json"),
        "data_hashes": data_hashes,
        "script_hashes": script_hashes
    }
    
    out_file = "results/stage72/STAGE72_REPRODUCIBILITY.json"
    with open(out_file, "w") as f:
        json.dump(repro, f, indent=2)
        
    print(f"  Reproducibility log created: {out_file}")

if __name__ == "__main__":
    main()
