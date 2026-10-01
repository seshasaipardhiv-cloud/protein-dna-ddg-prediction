"""
Stage 75 - Script 23: Cryptographic Reproducibility Manifest
Generates complete cryptographic provenance metadata:
  - Git commit hash
  - Python & library versions
  - Random seeds
  - Hashes of all input data, pipeline scripts, and generated artifacts
  - Architectural parameters and complex counts
Outputs:
  results/stage75/STAGE75_REPRODUCIBILITY.json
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
    print("=== Stage 75 - Step 23: Cryptographic Reproducibility Manifest ===")
    os.makedirs("results/stage75", exist_ok=True)
    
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
    scripts_dir = "scripts/stage75_mechanism_conditional_residual_field"
    script_files = sorted(glob.glob(os.path.join(scripts_dir, "*.py")))
    script_hashes = {os.path.basename(f): get_file_sha256(f) for f in script_files}
    
    # 3. Input Hashes
    input_files = [
        "results/stage66/STAGE66_PREDICTIONS.csv",
        "results/stage73/STAGE73_PREDICTIONS.csv",
        "results/stage73/STAGE73_OOF_PREDICTIONS.csv",
        "results/stage70/stage70_aligned_dev.parquet",
        "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
        "results/stage42/pda_features_bench.parquet",
        "results/stage70/stage70_expert_predictions_bench.csv"
    ]
    input_hashes = {f: get_file_sha256(f) for f in input_files}
    
    # 4. Output Artifact Hashes
    output_files = [
        "results/stage75/STAGE75_PREDICTIONS.csv",
        "results/stage75/STAGE75_RESULT.json",
        "results/stage75/STAGE75_RESULT.txt",
        "results/stage75/STAGE75_FROZEN_CONFIG.json",
        "results/stage75/STAGE75_OOF_PREDICTIONS.csv",
        "results/stage75/STAGE75_MECHANISM_POSTERIORS.csv",
        "results/stage75/STAGE75_MECHANISM_FEATURES.csv",
        "results/stage75/STAGE75_TAIL_SPECIALISTS.csv",
        "results/stage75/STAGE75_COUNTERFACTUAL_FIELD.csv",
        "results/stage75/STAGE75_EXPERT_LATENT.csv",
        "results/stage75/STAGE75_OOD_ANALYSIS.csv",
        "results/stage75/STAGE75_CONFIDENCE.csv",
        "results/stage75/STAGE75_TAIL_ANALYSIS.csv",
        "results/stage75/STAGE75_MECHANISM_ANALYSIS.csv",
        "results/stage75/STAGE75_ABLATION.csv",
        "results/stage75/STAGE75_HOLDOUT_RESULTS.csv",
        "results/stage75/STAGE75_BOOTSTRAP_RESULTS.csv",
        "results/stage75/STAGE75_RANDOM_ORACLE.csv",
        "results/stage75/STAGE75_NEGATIVE_CONTROLS.csv",
        "results/stage75/STAGE75_COMPLEX_ANALYSIS.csv",
        "results/stage75/STAGE75_LEAKAGE_AUDIT.json"
    ]
    output_hashes = {os.path.basename(f): get_file_sha256(f) for f in output_files if os.path.exists(f)}
    
    # 5. Cohort Metrics & Structural Parameters
    cohort_params = {
        "n_dev_mutations": 1180,
        "n_bench_mutations": 976,
        "n_bench_complexes": 93,
        "sst_frozen": 1444.0118,
        "stage73_anchor_sse": 1015.6695,
        "target_maximum_sse": 866.4071,
        "target_capital_r2": 0.400000
    }
    
    manifest = {
        "stage": 75,
        "system_name": "Stage 75 Mechanism-Conditional Mixture of Residual Laws + Extreme-Tail Specialists + Counterfactual State-Delta Field + OOD Robust Fusion",
        "environment": env_info,
        "cohort_parameters": cohort_params,
        "pipeline_script_hashes": script_hashes,
        "input_dataset_hashes": input_hashes,
        "output_artifact_hashes": output_hashes
    }
    
    out_file = "results/stage75/STAGE75_REPRODUCIBILITY.json"
    with open(out_file, "w") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"  Saved STAGE75_REPRODUCIBILITY.json")
    print(f"  Hashed {len(script_hashes)} pipeline scripts, {len(input_hashes)} input datasets, {len(output_hashes)} output artifacts.")

if __name__ == "__main__":
    main()
