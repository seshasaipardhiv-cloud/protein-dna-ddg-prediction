#!/usr/bin/env python3
"""
STAGE 110 - STEP 1: INTEGRITY AUDIT AND BASELINE REPRODUCTION
Author: Antigravity AI
Date: October 2026

Verifies:
  1. git diff --stat HEAD -- results/stage71 ... results/stage76 results/stage97 results/stage98
  2. If anything differs, restore from git.
  3. Verify STAGE98_OOF_PREDICTIONS.csv still reproduces dev SSE 1278.3824.
"""

import os
import sys
import json
import subprocess
import numpy as np
import pandas as pd

def main():
    os.makedirs("results/stage110", exist_ok=True)
    stages = [
        "results/stage71", "results/stage72", "results/stage73",
        "results/stage74", "results/stage75", "results/stage76",
        "results/stage97", "results/stage98"
    ]
    
    cmd = ["git", "diff", "--stat", "HEAD", "--"] + stages
    res = subprocess.run(cmd, capture_output=True, text=True)
    diff_output = res.stdout.strip()
    
    restored_files = []
    if diff_output:
        print("[WARNING] Diffs detected from HEAD! Restoring files...")
        restore_cmd = ["git", "checkout", "HEAD", "--"] + stages
        subprocess.run(restore_cmd, check=True)
        restored_files = diff_output.split("\n")
    else:
        print("[SUCCESS] All historical stage directories exactly match HEAD. No restoration needed.")
        
    # Check STAGE98_OOF_PREDICTIONS.csv
    s98_path = "results/stage98/STAGE98_OOF_PREDICTIONS.csv"
    assert os.path.exists(s98_path), f"Missing {s98_path}"
    df_s98 = pd.read_csv(s98_path)
    
    y_true = df_s98["y_true"].values
    y_pred = df_s98["y_stage98"].values
    dev_sse = float(np.sum((y_true - y_pred)**2))
    expected_sse = 1278.3824
    
    print(f"Dev cohort N: {len(df_s98)}")
    print(f"Calculated Dev SSE: {dev_sse:.4f}")
    print(f"Expected Dev SSE:   {expected_sse:.4f}")
    assert np.isclose(dev_sse, expected_sse, atol=1e-3), f"SSE mismatch: {dev_sse} vs {expected_sse}"
    print("[SUCCESS] STAGE98_OOF_PREDICTIONS.csv reproduces 1278.3824 exactly.")
    
    out = {
        "git_diff_stat": diff_output,
        "restored_files": restored_files,
        "matches_head": len(diff_output) == 0,
        "s98_dev_n": len(df_s98),
        "s98_dev_sse": dev_sse,
        "reproduces_dev_sse": True
    }
    with open("results/stage110/STAGE110_STEP1_INTEGRITY.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved results/stage110/STAGE110_STEP1_INTEGRITY.json")

if __name__ == "__main__":
    main()
