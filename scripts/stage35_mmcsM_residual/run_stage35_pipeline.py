"""
Stage 35: Master Pipeline Orchestrator
======================================
Executes the full end-to-end Stage 35 pipeline:
Steps 01 through 13.
"""

import os
import sys
import time
import subprocess

STEPS = [
    ("Step 01: Verify Stage 34 Result & Audit Alpha", "scripts/stage35_mmcsM_residual/verify_stage34_result.py"),
    ("Step 02: Build OOF Residuals", "scripts/stage35_mmcsM_residual/build_oof_residuals.py"),
    ("Step 03: Run Alpha Sweep & Calibration", "scripts/stage35_mmcsM_residual/run_alpha_sweep.py"),
    ("Step 04: Train Component-Level Residual Blocks", "scripts/stage35_mmcsM_residual/train_residual_blocks.py"),
    ("Step 05: Reverse Augmentation Ablation", "scripts/stage35_mmcsM_residual/run_reverse_augmentation.py"),
    ("Step 06: 5-Fold GroupKFold Cross-Validation", "scripts/stage35_mmcsM_residual/run_group_cv.py"),
    ("Step 07: Leave-One-Complex-Out (LOCO) Evaluation", "scripts/stage35_mmcsM_residual/run_loco.py"),
    ("Step 08: Run Benchmark & 20 Ablations (A to T)", "scripts/stage35_mmcsM_residual/run_benchmark.py"),
    ("Step 09: Run Comprehensive Statistics (Bootstrap & Permutation)", "scripts/stage35_mmcsM_residual/run_statistics.py"),
    ("Step 10: Run Negative Controls Suite", "scripts/stage35_mmcsM_residual/run_negative_controls.py"),
    ("Step 11: Run Leakage & Information Flow Audit", "scripts/stage35_mmcsM_residual/audit_stage35_leakage.py"),
    ("Step 12: Generate 24 Diagnostic Visualizations", "scripts/stage35_mmcsM_residual/generate_visualizations.py"),
    ("Step 13: Generate Final Report & Frozen Config", "scripts/stage35_mmcsM_residual/generate_final_report.py"),
]


def run_command(desc: str, script: str):
    print("=" * 80)
    print(f"RUNNING: {desc}")
    print(f"Script : {script}")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, script], check=True)
    t1 = time.time()
    print(f"✓ Finished in {t1 - t0:.2f}s\n")


def main():
    t_start = time.time()
    print("=" * 80)
    print("STAGE 35: MASTER EXECUTION PIPELINE")
    print("=" * 80)

    for desc, script in STEPS:
        run_command(desc, script)

    t_end = time.time()
    print("=" * 80)
    print(f"STAGE 35 COMPLETE. Total elapsed time: {t_end - t_start:.2f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
