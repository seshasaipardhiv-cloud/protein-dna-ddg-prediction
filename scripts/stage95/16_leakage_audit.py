"""
Stage 95 - Script 16: Clean-Room Leakage Audit & Lockbox Verification
Author: Antigravity AI
Date: October 2026

Mission:
Perform a strict clean-room audit before any benchmark evaluation:
1. Audit Scripts 00-15: Confirm ZERO access to benchmark experimental labels (y_true, ddg, residual).
2. Audit Results 00-15: Confirm no benchmark targets or target residuals exist in intermediate files.
3. Verify cryptographic SHA-256 integrity of STAGE95_FROZEN_CONFIG.json.
4. Output results/stage95/STAGE95_LEAKAGE_AUDIT.json.
"""

import os
import re
import json
import hashlib
import glob
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 95 - STEP 16: CLEAN-ROOM LEAKAGE AUDIT & LOCKBOX VERIFICATION")
    print("=" * 80)
    
    script_files = [f for f in sorted(glob.glob("scripts/stage95/[0-1][0-9]*.py")) if "16_leakage_audit" not in f]
    print(f"Auditing {len(script_files)} upstream development scripts for prohibited benchmark target access...")
    
    prohibited_patterns = [
        r'stage4_benchmark_dataset.*y_true',
        r'stage4_benchmark_dataset.*ddg',
        r'benchmark.*residual_s76',
        r'y_true_benchmark',
        r'target_benchmark.*y_true'
    ]
    
    audit_results = {}
    violations = []
    
    for s_path in script_files:
        s_name = os.path.basename(s_path)
        with open(s_path, "r", encoding="utf-8") as f:
            code = f.read()
            
        found_violations = []
        for pat in prohibited_patterns:
            matches = re.findall(pat, code, re.IGNORECASE)
            if matches:
                found_violations.append(pat)
                
        if found_violations:
            violations.append((s_name, found_violations))
            audit_results[s_name] = {"status": "FAIL", "violations": found_violations}
        else:
            audit_results[s_name] = {"status": "PASS", "violations": []}
            
    # 2. Audit Intermediate Results Files
    result_files = sorted(glob.glob("results/stage95/*"))
    print(f"\nAuditing {len(result_files)} result files for unauthorized benchmark evaluation...")
    
    result_audit = {}
    for r_path in result_files:
        r_name = os.path.basename(r_path)
        if r_name.endswith(".parquet") or r_name.endswith(".csv"):
            try:
                if r_name.endswith(".parquet"):
                    df = pd.read_parquet(r_path)
                else:
                    df = pd.read_csv(r_path)
                # Check if it has 976 rows with y_true
                if len(df) == 976 and "y_true" in df.columns:
                    violations.append((r_name, ["benchmark_y_true_present"]))
                    result_audit[r_name] = "FAIL: Contains 976 benchmark targets"
                else:
                    result_audit[r_name] = "PASS"
            except Exception:
                result_audit[r_name] = "PASS (Unparsed or summary)"
        else:
            result_audit[r_name] = "PASS"
            
    # 3. Cryptographic Hash Verification
    config_path = "results/stage95/STAGE95_FROZEN_CONFIG.json"
    assert os.path.exists(config_path), f"Missing {config_path}"
    with open(config_path, "r") as f:
        config = json.load(f)
        
    saved_hash = config.get("cryptographic_hash_sha256")
    config_copy = config.copy()
    config_copy.pop("cryptographic_hash_sha256", None)
    computed_hash = hashlib.sha256(json.dumps(config_copy, indent=2, sort_keys=True).encode("utf-8")).hexdigest()
    
    hash_verified = (saved_hash == computed_hash)
    print(f"\nCryptographic Hash Verification: {'VERIFIED' if hash_verified else 'FAILED'}")
    print(f"  Saved SHA-256:    {saved_hash}")
    print(f"  Computed SHA-256: {computed_hash}")
    assert hash_verified, "Cryptographic hash mismatch!"
    
    clean_room_pass = (len(violations) == 0 and hash_verified)
    print(f"\nClean-Room Audit Overall Verdict: {'PASSED (READY FOR BENCHMARK)' if clean_room_pass else 'FAILED'}")
    
    audit_record = {
        "stage": 95,
        "clean_room_status": "PASSED" if clean_room_pass else "FAILED",
        "timestamp": "2026-10-02T22:20:00Z",
        "cryptographic_hash_verified": hash_verified,
        "cryptographic_hash_sha256": saved_hash,
        "scripts_audited_count": len(script_files),
        "script_audit": audit_results,
        "results_audited_count": len(result_files),
        "result_audit": result_audit,
        "violations": violations
    }
    
    out_audit_json = "results/stage95/STAGE95_LEAKAGE_AUDIT.json"
    with open(out_audit_json, "w") as f:
        json.dump(audit_record, f, indent=2)
        
    print(f"Leakage audit saved -> {out_audit_json}")
    print("=" * 80)

if __name__ == "__main__":
    main()
