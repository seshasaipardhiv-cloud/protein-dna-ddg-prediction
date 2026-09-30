"""
Stage 31 — Master Pipeline Orchestrator
=======================================
Executes the full Stage 31 pipeline end-to-end:
    01. build_state_graphs.py
    02. build_oof_stage26_targets.py
    03. fit_state_potential.py
    04. fit_calibration.py
    05. run_stage31_pipeline.py
    06. run_stage31_statistics.py
    07. audit_stage31_leakage.py
    08. generate_visualizations.py
    09. generate_final_report.py
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("Step 01: Build State Graphs", "scripts/stage31_thermodynamic_landscape/build_state_graphs.py"),
    ("Step 02: Build OOF Targets & Pairs", "scripts/stage31_thermodynamic_landscape/build_oof_stage26_targets.py"),
    ("Step 03: Fit State Potential Model", "scripts/stage31_thermodynamic_landscape/fit_state_potential.py"),
    ("Step 04: Fit Calibration & Uncertainty", "scripts/stage31_thermodynamic_landscape/fit_calibration.py"),
    ("Step 05: Benchmark Evaluation & Safety Gate", "scripts/stage31_thermodynamic_landscape/run_stage31_pipeline.py"),
    ("Step 06: Statistical Significance & Bootstrap", "scripts/stage31_thermodynamic_landscape/run_stage31_statistics.py"),
    ("Step 07: Leakage & Information Flow Audits", "scripts/stage31_thermodynamic_landscape/audit_stage31_leakage.py"),
    ("Step 08: Generate Visualizations", "scripts/stage31_thermodynamic_landscape/generate_visualizations.py"),
    ("Step 09: Final Reports & Artifact Generation", "scripts/stage31_thermodynamic_landscape/generate_final_report.py"),
]


def main():
    print("=" * 80)
    print("STAGE 31 MASTER PIPELINE ORCHESTRATOR")
    print("=" * 80)
    t0 = time.time()

    for name, script_path in STEPS:
        print(f"\n>>> Running {name} ({script_path})...")
        res = subprocess.run([sys.executable, script_path], check=True)
        if res.returncode != 0:
            print(f"FAILED: {name}")
            sys.exit(res.returncode)

    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print(f"STAGE 31 PIPELINE COMPLETED IN {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
