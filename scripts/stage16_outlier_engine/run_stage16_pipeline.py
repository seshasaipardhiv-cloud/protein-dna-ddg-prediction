"""
Stage 16 Master Pipeline Runner: Robust Major-Population Outlier Exclusion Engine
================================================================================
Executes the full end-to-end Stage 16 pipeline from Step 00 through Step 11:
  00: Freeze Stage 15 Champion & Lock Input External Pool
  01: Hierarchical Major-Population Distribution Profiler
  02: Multi-Signal Outlier Detector & Audit Generator
  03: Audit and Generate Filtered Pools
  04: Visualize Outlier Filters and Distributions
  05: Negative-Control Naive Outlier Filter Evaluation
  06: Pretrain Experts on Filtered Pools
  07: Cross-Dataset Transfer & PDB GroupKFold Evaluation
  08: Champion Gate & Safety Stacking System
  09: Primary Ablation Matrix Evaluation (9 Strategies)
  10: Paired Bootstrap Significance & Uncertainty Analysis
  11: Final Report, Scorecard, and Manifest

Usage:
  python scripts/stage16_outlier_engine/run_stage16_pipeline.py
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("Step 00: Freeze Champion & Lock Input", "scripts/stage16_outlier_engine/00_freeze_stage15_champion_and_input.py"),
    ("Step 01: Hierarchical Distribution Profiler", "scripts/stage16_outlier_engine/01_hierarchical_distribution_profiler.py"),
    ("Step 02: Multi-Signal Outlier Detector", "scripts/stage16_outlier_engine/02_multisignal_outlier_detector.py"),
    ("Step 03: Audit and Generate Pools", "scripts/stage16_outlier_engine/03_audit_and_generate_pools.py"),
    ("Step 04: Visualize Outlier Filter", "scripts/stage16_outlier_engine/04_visualize_outlier_filter.py"),
    ("Step 05: Negative-Control Naive Filter", "scripts/stage16_outlier_engine/05_negative_control_naive_filter.py"),
    ("Step 06: Pretrain on Filtered Pools", "scripts/stage16_outlier_engine/06_pretrain_on_filtered_pools.py"),
    ("Step 07: Transfer & GroupKFold Evaluation", "scripts/stage16_outlier_engine/07_transfer_and_groupkfold_evaluation.py"),
    ("Step 08: Champion Gate & Safety Stacking", "scripts/stage16_outlier_engine/08_champion_gate_and_safety.py"),
    ("Step 09: Primary Ablation Matrix", "scripts/stage16_outlier_engine/09_primary_ablation_matrix.py"),
    ("Step 10: Paired Bootstrap Significance", "scripts/stage16_outlier_engine/10_paired_bootstrap_and_significance.py"),
    ("Step 11: Final Report and Decision", "scripts/stage16_outlier_engine/11_final_report_and_decision.py"),
]


def main():
    print("=" * 80)
    print("STARTING FULL STAGE 16 END-TO-END PIPELINE EXECUTION")
    print("=" * 80)
    start_time = time.time()
    python_exe = sys.executable

    for idx, (name, script) in enumerate(STEPS):
        print(f"\n[{idx+1}/{len(STEPS)}] Running {name} ({script})...")
        t0 = time.time()
        res = subprocess.run([python_exe, script], capture_output=True, text=True)
        elapsed = time.time() - t0

        if res.returncode != 0:
            print(f"FAILED: {name} exited with returncode {res.returncode}")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(1)
        else:
            print(f"COMPLETED: {name} in {elapsed:.1f}s")

    total_time = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"STAGE 16 PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
