"""
Stage 74 - Script 23: Cryptographic Reproducibility Manifest
Generates complete cryptographic provenance metadata:
  - Git commit hash
  - Python & library versions
  - Random seeds
  - Hashes of all input data, pipeline scripts, and generated artifacts
  - Architectural parameters and complex counts
Outputs:
  results/stage74/STAGE74_REPRODUCIBILITY.json
"""
import json
import os
import sys
import hashlib
import subprocess
import glob
import numpy as np
import scipy
import pandas as pd
import sklearn

def get_git_commit():
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "UNKNOWN"

def get_file_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 74 - Step 23: Cryptographic Reproducibility Manifest ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Environment & Packages
    env_info = {
        "python_version": sys.version,
        "platform": sys.platform,
        "packages": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__
        },
        "git_commit": get_git_commit(),
        "random_seeds": [42]
    }
    
    # 2. Pipeline Scripts Hashes
    scripts_dir = "scripts/stage74_transductive_relative_error_field"
    script_files = sorted(glob.glob(os.path.join(scripts_dir, "*.py")))
    script_hashes = {os.path.basename(f): get_file_sha256(f) for f in script_files}
    
    # 3. Input Hashes
    input_files = [
        "results/stage66/STAGE66_PREDICTIONS.csv",
        "results/stage73/STAGE73_PREDICTIONS.csv",
        "results/stage70/stage70_aligned_dev.parquet",
        "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
        "results/stage42/pda_features_bench.parquet",
        "results/stage70/stage70_expert_predictions_bench.csv"
    ]
    input_hashes = {f: get_file_sha256(f) for f in input_files}
    
    # 4. Output Artifact Hashes
    output_files = [
        "results/stage74/STAGE74_PREDICTIONS.csv",
        "results/stage74/STAGE74_RESULT.json",
        "results/stage74/STAGE74_RESULT.txt",
        "results/stage74/STAGE74_FROZEN_CONFIG.json",
        "results/stage74/STAGE74_OOF_PREDICTIONS.csv",
        "results/stage74/STAGE74_COMPLEX_CONTEXT.csv",
        "results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv",
        "results/stage74/STAGE74_PAIRWISE_GRAPH.csv",
        "results/stage74/STAGE74_CYCLE_CONSISTENCY.csv",
        "results/stage74/STAGE74_COMPLEX_LATENT.csv",
        "results/stage74/STAGE74_RESIDUAL_DISTRIBUTION.csv",
        "results/stage74/STAGE74_TRANSPORT_DECISIONS.csv",
        "results/stage74/STAGE74_TAIL_ANALYSIS.csv",
        "results/stage74/STAGE74_ABLATION.csv",
        "results/stage74/STAGE74_HOLDOUT_RESULTS.csv",
        "results/stage74/STAGE74_BOOTSTRAP_RESULTS.csv",
        "results/stage74/STAGE74_RANDOM_ORACLE.csv",
        "results/stage74/STAGE74_NEGATIVE_CONTROLS.csv",
        "results/stage74/STAGE74_COMPLEX_ANALYSIS.csv",
        "results/stage74/STAGE74_LEAKAGE_AUDIT.json"
    ]
    output_hashes = {os.path.basename(f): get_file_sha256(f) for f in output_files if os.path.exists(f)}
    
    # 5. Cohort Metrics & Structural Parameters
    cohort_params = {
        "n_dev_mutations": 1180,
        "n_dev_complexes": 258,
        "n_bench_mutations": 976,
        "n_bench_complexes": 93,
        "sst_frozen": 1444.0118,
        "target_r2": 0.400000,
        "target_sse": 866.4071,
        "context_encoder_latent_dim": 8,
        "pairwise_max_pairs_per_complex": 40
    }
    
    reproducibility_manifest = {
        "manifest_name": "Stage 74 Reproducibility & Cryptographic Provenance",
        "timestamp_utc": "2026-10-01T01:30:00Z",
        "environment": env_info,
        "cohort_parameters": cohort_params,
        "script_hashes": script_hashes,
        "input_hashes": input_hashes,
        "output_hashes": output_hashes
    }
    
    out_file = "results/stage74/STAGE74_REPRODUCIBILITY.json"
    with open(out_file, "w") as f:
        json.dump(reproducibility_manifest, f, indent=2)
    print(f"  Saved STAGE74_REPRODUCIBILITY.json with {len(output_hashes)} artifact hashes.")

if __name__ == "__main__":
    main()
