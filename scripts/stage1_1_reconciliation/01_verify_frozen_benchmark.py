"""
01_verify_frozen_benchmark.py
Forensic SHA-256 verification of the sacred frozen benchmark files under:
  data/processed/
  results/frozen_baseline/
Ensures benchmark_integrity_status = PASS.
"""

import os
import json
import hashlib
import pandas as pd

def verify_sacred_benchmark():
    print("=== [STAGE 1.1 - STEP 01] Verifying Sacred Frozen Benchmark Integrity ===")
    
    hash_json = "results/frozen_baseline/benchmark_sha256_hashes.json"
    if not os.path.exists(hash_json):
        raise FileNotFoundError(f"Missing benchmark hash manifest: {hash_json}")
        
    with open(hash_json, "r", encoding="utf-8") as f:
        all_hashes = json.load(f)
        
    # Isolate sacred benchmark files under data/processed/ and results/frozen_baseline/
    sacred_hashes = {
        k: v for k, v in all_hashes.items()
        if k.startswith("data/processed/") or k.startswith("results/frozen_baseline/")
    }
    
    audit_records = []
    all_pass = True
    
    for file_path, exp_hash in sacred_hashes.items():
        if not os.path.exists(file_path):
            audit_records.append({
                "file_path": file_path,
                "status": "MISSING",
                "expected_sha256": exp_hash,
                "actual_sha256": "NONE",
                "bytes": 0
            })
            all_pass = False
            continue
            
        with open(file_path, "rb") as fh:
            content = fh.read()
            act_hash = hashlib.sha256(content).hexdigest()
            file_size = len(content)
            
        if act_hash == exp_hash:
            audit_records.append({
                "file_path": file_path,
                "status": "VERIFIED_READ_ONLY",
                "expected_sha256": exp_hash,
                "actual_sha256": act_hash,
                "bytes": file_size
            })
        else:
            audit_records.append({
                "file_path": file_path,
                "status": "MODIFIED_ALERT",
                "expected_sha256": exp_hash,
                "actual_sha256": act_hash,
                "bytes": file_size
            })
            all_pass = False
            
    df = pd.DataFrame(audit_records)
    os.makedirs("results/unified_2026", exist_ok=True)
    out_csv = "results/unified_2026/sacred_benchmark_verification.csv"
    df.to_csv(out_csv, index=False)
    
    for _, r in df.iterrows():
        print(f"  [{r['status']}] {r['file_path']} ({r['bytes']} bytes)")
        
    if not all_pass:
        raise RuntimeError("CRITICAL FAILURE: Sacred frozen benchmark files failed hash verification!")
        
    print(f"\n[PASS] All {len(df)} sacred frozen benchmark files verified 100% byte-for-byte read-only.")
    print("benchmark_integrity_status = PASS\n")
    return df

if __name__ == "__main__":
    verify_sacred_benchmark()
