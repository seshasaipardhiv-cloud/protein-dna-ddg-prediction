"""
Stage 30 — Master Pipeline Orchestrator
=======================================
Executes the complete Stage 30 pipeline sequentially:
    00_verify_stage26_baseline.py
    01_build_transformation_atlas.py
    02_build_oof_stage26_residuals.py
    03_retrieve_transformations.py
    04_fit_kernel_and_shrinkage.py
    05_run_benchmark_evaluation.py
    06_run_statistics.py
    07_generate_visualizations.py
    audit_stage30_leakage.py
    08_generate_final_report.py
"""

import os
import sys
import subprocess
import time


STEPS = [
    ("Step 00: Verify Stage 26 Baseline", "scripts/stage30_mutation_transform/00_verify_stage26_baseline.py"),
    ("Step 01: Build Transformation Atlas", "scripts/stage30_mutation_transform/01_build_transformation_atlas.py"),
    ("Step 02: Build OOF Residuals & Atlases", "scripts/stage30_mutation_transform/02_build_oof_stage26_residuals.py"),
    ("Step 03: Retrieve Transformations & Scientific Tests", "scripts/stage30_mutation_transform/03_retrieve_transformations.py"),
    ("Step 04: Calibrate Kernel & Shrinkage", "scripts/stage30_mutation_transform/04_fit_kernel_and_shrinkage.py"),
    ("Step 05: Benchmark Evaluation & Safety Gate", "scripts/stage30_mutation_transform/05_run_benchmark_evaluation.py"),
    ("Step 06: Statistical Significance & Bootstrap", "scripts/stage30_mutation_transform/06_run_statistics.py"),
    ("Step 07: Generate Visualizations", "scripts/stage30_mutation_transform/07_generate_visualizations.py"),
    ("Step 08A: Leakage & Information Flow Audits", "scripts/stage30_mutation_transform/audit_stage30_leakage.py"),
    ("Step 08B: Final Reports & Artifact Generation", "scripts/stage30_mutation_transform/08_generate_final_report.py"),
]


def main():
    print("=" * 80)
    print("STAGE 30 MASTER PIPELINE ORCHESTRATOR")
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
    print(f"STAGE 30 PIPELINE COMPLETED IN {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
