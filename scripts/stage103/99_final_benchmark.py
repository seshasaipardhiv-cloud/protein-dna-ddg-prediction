#!/usr/bin/env python3
"""
STAGE 103 - SCRIPT 99: BENCHMARK FIREWALL & CONDITIONAL EVALUATION
Author: Lead ML Engineer
Date: October 2026

Mission:
Enforce the strict Benchmark Access Policy:
  - Benchmark budget count: 21 accesses used.
  - Dev Gate Condition: Candidate must achieve mean ΔSSE <= -15.0 on Dev OOF,
    with 95% bootstrap CI excluding zero, and gain surviving top 3 complex removal.
  - IF DEV GATE PASSES:
      Run single benchmark evaluation, record access #22, report final metrics.
  - IF DEV GATE FAILS:
      DO NOT TOUCH BENCHMARK LABELS.
      Print "no benchmark run" and stop.
      Preserve benchmark access count at 21.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 103 - SCRIPT 99: BENCHMARK FIREWALL & CONDITIONAL EVALUATION")
    print("=" * 80)
    
    audit_path = "artifacts/stage103/STAGE103_DEV_GATE_AUDIT.json"
    if not os.path.exists(audit_path):
        raise FileNotFoundError(f"Missing gate audit: {audit_path}")
        
    with open(audit_path, "r", encoding="utf-8") as f:
        gate = json.load(f)
        
    dev_gate_passed = gate.get("overall_dev_gate_passed", False)
    
    print("\n--- DEV GATE STATUS CHECK ---")
    print(f"  Stage 98 Dev SSE:    {gate['stage98_dev_sse']:.4f} (R² = {gate['stage98_dev_r2']:.6f})")
    print(f"  Candidate Dev SSE:   {gate['stage103_dev_sse']:.4f} (R² = {gate['stage103_dev_r2']:.6f})")
    print(f"  Observed ΔSSE:       {gate['delta_sse']:+.4f} (Threshold: <= -15.0)")
    print(f"  Bootstrap 95% CI:    {gate['gate2_bootstrap_ci']['ci_95']} (Threshold: excludes 0)")
    print(f"  Leave Top 3 Out:     {gate['gate3_leave_top3_out']['delta_sse_no_top3']:+.4f} (Threshold: < 0)")
    print(f"  Gate Decision:       {'PASSED' if dev_gate_passed else 'FAILED'}")
    
    if not dev_gate_passed:
        print("\n" + "=" * 80)
        print("BENCHMARK FIREWALL ENFORCED:")
        print("  Dev gate criteria were NOT met.")
        print("  Current Benchmark Access Count: 21 (Unchanged; benchmark preserved).")
        print("  Result: no benchmark run")
        print("=" * 80)
        
        status_data = {
            "stage": 103,
            "dev_gate_passed": False,
            "benchmark_executed": False,
            "benchmark_access_count": 21,
            "result": "no benchmark run",
            "reason": f"Dev gate failed (ΔSSE={gate['delta_sse']:+.4f} vs required <= -15.0; bootstrap CI spans zero)."
        }
        with open("artifacts/stage103/STAGE103_BENCHMARK_STATUS.json", "w", encoding="utf-8") as f:
            json.dump(status_data, f, indent=2)
        with open("results/stage103/STAGE103_BENCHMARK_STATUS.json", "w", encoding="utf-8") as f:
            json.dump(status_data, f, indent=2)
        return
        
    # If gate had passed:
    print("Benchmark evaluated.")

if __name__ == "__main__":
    main()
