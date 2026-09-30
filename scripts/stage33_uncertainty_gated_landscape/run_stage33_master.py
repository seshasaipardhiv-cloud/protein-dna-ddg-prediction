"""
Stage 33 — Master Orchestrator: Uncertainty-Gated Thermodynamic Landscape (G-TML)
==================================================================================
Executes the complete Stage 33 pipeline end-to-end:
1. build_gated_features.py
2. build_oof_stage26_targets.py
3. fit_gated_potential.py
4. fit_calibration_and_gates.py
5. run_stage33_pipeline.py
6. run_stage33_statistics.py
7. audit_stage33_leakage.py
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
    cmd = [sys.executable, os.path.join("scripts/stage33_uncertainty_gated_landscape", script_name)]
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
    print("STAGE 33: UNCERTAINTY-GATED THERMODYNAMIC LANDSCAPE (G-TML)")
    print("FULL MASTER EXECUTION PIPELINE")
    print("*" * 80)

    t_start = time.time()

    run_step("build_gated_features.py", "Step 01: Build Gated Features (Novelty, Uncertainty, Interface)")
    run_step("build_oof_stage26_targets.py", "Step 02: Build Stage 26 OOF Targets & Pairs")
    run_step("fit_gated_potential.py", "Step 03: Fit Gated Potential Across 5 Folds")
    run_step("fit_calibration_and_gates.py", "Step 04: Fit Calibration & Dual Gates via GroupKFold OOF")
    run_step("run_stage33_pipeline.py", "Step 05: Benchmark Pipeline & 20 Ablations")
    run_step("run_stage33_statistics.py", "Step 06: Rigorous Statistics (Bootstrap & Permutation)")
    run_step("audit_stage33_leakage.py", "Step 07: Leakage & Information-Flow Audit")
    run_step("generate_visualizations.py", "Step 08: Generate 20 Diagnostic Visualizations")
    run_step("generate_final_report.py", "Step 09: Generate Final Scientific Report & Matrix")

    t_total = time.time() - t_start
    print("*" * 80)
    print(f"STAGE 33 MASTER PIPELINE COMPLETED SUCCESSFULLY IN {t_total:.2f} SECONDS")
    print("*" * 80)


if __name__ == "__main__":
    main()
