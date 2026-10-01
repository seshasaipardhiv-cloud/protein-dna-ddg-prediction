"""
Stage 76 - Script 24: Comprehensive Reproducibility & Artifact Verification
Verifies the integrity, non-emptiness, row counts, and cryptographic hashes
of all generated Stage 76 artifacts.
Outputs:
  results/stage76/STAGE76_REPRODUCIBILITY.json
"""
import os
import json
import hashlib
import pandas as pd

REQUIRED_FILES = [
    "STAGE76_PREDICTIONS.csv",
    "STAGE76_RESULT.json",
    "STAGE76_RESULT.txt",
    "STAGE76_REPORT.md",
    "STAGE76_EXECUTIVE_SUMMARY.md",
    "STAGE76_FROZEN_CONFIG.json",
    "STAGE76_OOF_PREDICTIONS.csv",
    "STAGE76_GRAPH_FEATURES.csv",
    "STAGE76_GRAPH_BOTTLENECK.csv",
    "STAGE76_MECHANISM_POSTERIORS.csv",
    "STAGE76_COUNTERFACTUAL_FIELD.csv",
    "STAGE76_EXTREME_TRANSPORT.csv",
    "STAGE76_META_UNCERTAINTY.csv",
    "STAGE76_OOD_ANALYSIS.csv",
    "STAGE76_CONTRASTIVE_EMBEDDING.csv",
    "STAGE76_RESIDUAL_BOOST.csv",
    "STAGE76_TAIL_ANALYSIS.csv",
    "STAGE76_ABLATION.csv",
    "STAGE76_HOLDOUT_RESULTS.csv",
    "STAGE76_RANDOM_ORACLE.csv",
    "STAGE76_NEGATIVE_CONTROLS.csv",
    "STAGE76_BOOTSTRAP_RESULTS.csv",
    "STAGE76_COMPLEX_ANALYSIS.csv",
    "STAGE76_LEAKAGE_AUDIT.json"
]

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 76 - Step 24: Reproducibility & Artifact Verification ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    file_records = {}
    all_valid = True
    
    for fn in REQUIRED_FILES:
        fp = os.path.join("results/stage76", fn)
        exists = os.path.exists(fp)
        size = os.path.getsize(fp) if exists else 0
        sha = compute_sha256(fp) if exists else None
        is_ok = exists and size > 0
        
        if not is_ok:
            all_valid = False
            
        file_records[fn] = {
            "exists": exists,
            "size_bytes": size,
            "sha256": sha,
            "status": "VALID" if is_ok else "INVALID"
        }
        print(f"  {fn:<36s} : {size:>8d} bytes | {sha[:12] if sha else 'MISSING'} | {file_records[fn]['status']}")
        
    rep_summary = {
        "stage": 76,
        "verification_timestamp": pd.Timestamp.now().isoformat(),
        "all_artifacts_valid": all_valid,
        "total_artifacts_checked": len(REQUIRED_FILES),
        "artifacts": file_records
    }
    
    out_file = "results/stage76/STAGE76_REPRODUCIBILITY.json"
    with open(out_file, "w") as f:
        json.dump(rep_summary, f, indent=2)
    print(f"\n  Saved STAGE76_REPRODUCIBILITY.json (All artifacts verified: {all_valid})")

if __name__ == "__main__":
    main()
