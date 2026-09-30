"""
Stage 70 - Script 64: Reproducibility Manifest
Computes SHA-256 hashes of all pipeline scripts, intermediate models,
and final result files to establish an immutable audit trail.
Outputs:
  results/stage70/STAGE70_REPRODUCIBILITY.json
"""
import glob
import hashlib
import json
import os
import platform
import numpy as np
import pandas as pd
import scipy
import sklearn

def hash_file(path):
    if not os.path.exists(path):
        return "MISSING"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 70 - Step 64: Reproducibility Manifest ===")
    
    script_files = sorted(glob.glob("scripts/stage70_four_axis_breakthrough/*.py"))
    scripts_manifest = {os.path.basename(p): hash_file(p) for p in script_files}
    
    key_artifacts = [
        "results/stage70/STAGE70_PREDICTIONS.csv",
        "results/stage70/STAGE70_RESULT.json",
        "results/stage70/STAGE70_RESULT.txt",
        "results/stage70/STAGE70_FROZEN_CONFIG.json",
        "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
        "results/stage70/STAGE70_COMPONENT_MATRIX.csv",
        "results/stage70/STAGE70_ERROR_CORRELATION.csv",
        "results/stage70/STAGE70_ORACLE_GAP.csv",
        "results/stage70/STAGE70_PSEUDO_TARGET_RESULTS.csv",
        "results/stage70/STAGE70_HOLDOUT_RESULTS.csv",
        "results/stage70/STAGE70_BOOTSTRAP_RESULTS.csv",
        "results/stage70/STAGE70_NEGATIVE_CONTROLS.csv",
        "results/stage70/STAGE70_RANDOM_ORACLE.csv",
        "results/stage70/STAGE70_DOMAIN_ANALYSIS.csv",
        "results/stage70/STAGE70_LEAKAGE_AUDIT.json"
    ]
    artifacts_manifest = {os.path.basename(p): hash_file(p) for p in key_artifacts}
    
    reproducibility = {
        "stage": 70,
        "title": "Four-Axis Breakthrough System",
        "timestamp": pd.Timestamp.now().isoformat(),
        "environment": {
            "python_version": platform.python_version(),
            "os": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": scipy.__version__,
            "sklearn_version": sklearn.__version__
        },
        "scripts_manifest": scripts_manifest,
        "artifacts_manifest": artifacts_manifest,
        "status": "REPRODUCIBLE_MANIFEST_SEALED"
    }
    
    out_file = "results/stage70/STAGE70_REPRODUCIBILITY.json"
    with open(out_file, "w") as f:
        json.dump(reproducibility, f, indent=2)
    print(f"  Reproducibility manifest generated: {len(scripts_manifest)} scripts, {len(artifacts_manifest)} artifacts.")
    print(f"  Saved {out_file}")

if __name__ == "__main__":
    main()
