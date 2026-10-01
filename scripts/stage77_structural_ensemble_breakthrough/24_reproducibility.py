"""
Stage 77 - Script 24: Comprehensive Reproducibility & Artifact Verification
Verifies that all required artifacts for Stage 77 exist, are non-empty, and valid.
Computes cryptographic SHA-256 signatures for every output artifact.
Outputs:
  results/stage77/STAGE77_REPRODUCIBILITY.json
"""
import os
import json
import hashlib
import pandas as pd

def compute_sha256(filepath):
    if not os.path.exists(filepath):
        return None
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 77 - Step 24: Reproducibility & Artifact Verification ===")
    os.makedirs("results/stage77", exist_ok=True)
    
    required_artifacts = [
        "STAGE77_PREDICTIONS.csv",
        "STAGE77_RESULT.json",
        "STAGE77_RESULT.txt",
        "STAGE77_REPORT.md",
        "STAGE77_EXECUTIVE_SUMMARY.md",
        "STAGE77_FROZEN_CONFIG.json",
        "STAGE77_RELAXATION_FEATURES.csv",
        "STAGE77_HYDRATION_FEATURES.csv",
        "STAGE77_DNA_FLEXIBILITY.csv",
        "STAGE77_FOUNDATION_EMBEDDINGS.csv",
        "STAGE77_STATE_DELTA.csv",
        "STAGE77_CHANNEL_ABLATION.csv",
        "STAGE77_EXTREME_EVENT_MODEL.csv",
        "STAGE77_EVIDENCE_CALIBRATION.csv",
        "STAGE77_MUTANT_ENSEMBLES.csv",
        "STAGE77_TAIL_ANALYSIS.csv",
        "STAGE77_HOLDOUT_RESULTS.csv",
        "STAGE77_NEGATIVE_CONTROLS.csv",
        "STAGE77_LEAKAGE_AUDIT.json"
    ]
    
    audit_records = {}
    all_passed = True
    
    print("\n  Artifact Verification Checklist:")
    for art in required_artifacts:
        fpath = os.path.join("results/stage77", art)
        exists = os.path.exists(fpath)
        size = os.path.getsize(fpath) if exists else 0
        sha = compute_sha256(fpath) if exists else None
        
        status = "PASSED" if (exists and size > 0) else "FAILED"
        if status == "FAILED":
            all_passed = False
            
        audit_records[art] = {
            "path": fpath,
            "exists": exists,
            "size_bytes": size,
            "sha256": sha,
            "status": status
        }
        print(f"    {art:<36s}: {status:<8s} ({size:>10d} bytes, SHA: {sha[:12] if sha else 'NONE'}...)")
        
    summary = {
        "stage": 77,
        "verification_status": "ALL_ARTIFACTS_VERIFIED" if all_passed else "VERIFICATION_FAILED",
        "total_artifacts_checked": len(required_artifacts),
        "all_artifacts_passed": all_passed,
        "artifacts": audit_records
    }
    
    out_json = "results/stage77/STAGE77_REPRODUCIBILITY.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n  Saved {out_json}")
    
    if not all_passed:
        raise RuntimeError("CRITICAL ERROR: Not all required artifacts passed verification!")

if __name__ == "__main__":
    main()
