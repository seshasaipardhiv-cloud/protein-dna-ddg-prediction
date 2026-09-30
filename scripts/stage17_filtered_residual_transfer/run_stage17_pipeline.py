"""
Stage 17 Master Pipeline Runner: Filtered Representation -> Champion Residual Transfer Engine
=============================================================================================
Per Stage 17 Requirement 27:
  Executes the full end-to-end Stage 17 pipeline from Step 00 through Step 13:
    00: Verify & Freeze Stage 14/15 Champion
    01: Verify Stage 16 Filtered Pool & Control Pool
    02: Prepare Pretraining Feature Arrays
    03: Pretrain Filtered Representations & Control Experts
    04: Transfer Representations to 850 Training Set
    05: Generate Champion OOF & Compute Residual Targets
    06: Build Transfer-Aware Residual Dataset
    07: Train Residual Experts & Specialist Heads
    08: Train Reliability Gate and OOD Safety Filter
    09: Primary Ablation Matrix Evaluation (12 Configurations)
    10: Final Candidate Selection & Negative Control Analysis
    11: Paired Bootstrap Significance & Error Analysis
    12: Frozen Benchmark Evaluation & Champion Safety Gate
    13: Final Visualizations, Report & Reproducibility Manifest

Usage:
  python scripts/stage17_filtered_residual_transfer/run_stage17_pipeline.py
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("Step 00: Verify Champion", "scripts/stage17_filtered_residual_transfer/00_verify_champion.py"),
    ("Step 01: Verify Filtered Pool", "scripts/stage17_filtered_residual_transfer/01_verify_stage16_filtered_pool.py"),
    ("Step 02: Prepare Pretraining", "scripts/stage17_filtered_residual_transfer/02_prepare_pretraining.py"),
    ("Step 03: Pretrain Representations", "scripts/stage17_filtered_residual_transfer/03_pretrain_filtered_representations.py"),
    ("Step 04: Transfer to 850", "scripts/stage17_filtered_residual_transfer/04_transfer_to_850.py"),
    ("Step 05: Generate Champion OOF", "scripts/stage17_filtered_residual_transfer/05_generate_champion_OOF.py"),
    ("Step 06: Build Residual Dataset", "scripts/stage17_filtered_residual_transfer/06_build_residual_dataset.py"),
    ("Step 07: Train Residual Experts", "scripts/stage17_filtered_residual_transfer/07_train_residual_experts.py"),
    ("Step 08: Train Reliability Gates", "scripts/stage17_filtered_residual_transfer/08_train_reliability_and_OOD_gates.py"),
    ("Step 09: Primary Ablation Matrix", "scripts/stage17_filtered_residual_transfer/09_run_ablation_matrix.py"),
    ("Step 10: Final Candidate Selection", "scripts/stage17_filtered_residual_transfer/10_run_final_candidate.py"),
    ("Step 11: Bootstrap & Error Analysis", "scripts/stage17_filtered_residual_transfer/11_run_bootstrap_and_error_analysis.py"),
    ("Step 12: Frozen Benchmark Evaluation", "scripts/stage17_filtered_residual_transfer/12_run_frozen_benchmark.py"),
    ("Step 13: Final Report & Visualizations", "scripts/stage17_filtered_residual_transfer/13_generate_final_report.py"),
]


def main():
    print("=" * 80)
    print("STARTING FULL STAGE 17 END-TO-END PIPELINE EXECUTION")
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
    print(f"STAGE 17 PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
