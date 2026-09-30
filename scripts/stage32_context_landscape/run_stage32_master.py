"""
Stage 32 — Master Orchestrator: Context-Conditioned Thermodynamic Landscape
==========================================================================
Executes the complete Stage 32 pipeline end-to-end:
1. build_context_features.py
2. build_oof_stage26_targets.py
3. fit_context_landscape.py
4. fit_calibration.py
5. run_stage32_pipeline.py
6. run_stage32_statistics.py
7. audit_stage32_leakage.py
8. generate_visualizations.py
9. generate_final_report.py
"""

import os
import sys
import subprocess
import time


def run_step(script_name: str, desc: str):
    print("\n" + "=" * 80)
    print(f"EXECUTING: {desc} ({script_name})")
    print("=" * 80)
    t0 = time.time()
    cmd = [sys.executable, os.path.join("scripts/stage32_context_landscape", script_name)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR executing {script_name}:")
        print(res.stdout)
        print(res.stderr)
        sys.exit(1)
    print(res.stdout)
    dt = time.time() - t0
    print(f"✓ Completed in {dt:.2f} seconds.\n")


def main():
    print("*" * 80)
    print("STAGE 32: CONTEXT-CONDITIONED THERMODYNAMIC MUTATION LANDSCAPE (C-TML)")
    print("FULL MASTER EXECUTION PIPELINE")
    print("*" * 80)

    t_start = time.time()

    run_step("build_context_features.py", "Step 01: Build Context Features & Unbound Desolvation")
    run_step("build_oof_stage26_targets.py", "Step 02: Build Stage 26 OOF Targets & Pairs")
    run_step("fit_context_landscape.py", "Step 03: Fit Context-Conditioned Landscape")
    run_step("fit_calibration.py", "Step 04: Fit Calibration & OOF Shrinkage")
    run_step("run_stage32_pipeline.py", "Step 05: Benchmark Pipeline & 20 Ablations")
    run_step("run_stage32_statistics.py", "Step 06: Rigorous Statistics (Bootstrap & Permutation)")
    run_step("audit_stage32_leakage.py", "Step 07: Leakage & Information-Flow Audit")
    run_step("generate_visualizations.py", "Step 08: Generate 20 Diagnostic Visualizations")
    run_step("generate_final_report.py", "Step 09: Generate Final Scientific Report")

    t_total = time.time() - t_start
    print("*" * 80)
    print(f"STAGE 32 MASTER PIPELINE COMPLETED SUCCESSFULLY IN {t_total:.2f} SECONDS")
    print("*" * 80)


if __name__ == "__main__":
    main()
