"""
Stage 15 Master Pipeline Runner: Literature-Reproduction & Cross-Dataset Transfer
================================================================================
Executes the full end-to-end Stage 15 pipeline from Step 00 through Step 13:
  00: Freeze Stage 14 Champion Registry & Safety Fallback
  01: Build Comprehensive Literature Data Registry
  02: Construct Zero-Overlap Independent Pretraining Pool
  03: Faithful Literature Model Reproduction & Checkpoint
  04: Extract Faithfully Reproduced Literature Features
  05: Pretrain Dedicated Protein Mutation Expert
  06: Pretrain Dedicated DNA Mutation Expert
  07: Joint Multi-Task Pretraining with Domain Invariance
  08: Cross-Dataset Transfer & Parameter-Efficient Fine-Tuning
  09: Regularized Meta-Ensemble & Specialist Router
  10: Champion Gate & Safety Stacking Circuit Breaker
  11: Primary Ablation Matrix Evaluation (14 Models)
  12: Paired Bootstrap Significance & Top-100 Error Analysis
  13: Final Report, Decision, and Deliverables

Usage:
  python scripts/stage15_transfer_reproduction/run_stage15_pipeline.py
"""

import os
import sys
import subprocess
import time


STEPS = [
    ("Step 00: Freeze Stage 14 Champion", "scripts/stage15_transfer_reproduction/00_freeze_stage14_champion.py"),
    ("Step 01: Build Literature Registry", "scripts/stage15_transfer_reproduction/01_build_literature_registry.py"),
    ("Step 02: Build Independent Pretrain Pool", "scripts/stage15_transfer_reproduction/02_build_independent_pretrain_pool.py"),
    ("Step 03: Reproduce Literature Baselines", "scripts/stage15_transfer_reproduction/03_reproduce_literature_baselines.py"),
    ("Step 04: Extract Reproduced Features", "scripts/stage15_transfer_reproduction/04_extract_reproduced_features.py"),
    ("Step 05: Pretrain Protein Expert", "scripts/stage15_transfer_reproduction/05_pretrain_protein_expert.py"),
    ("Step 06: Pretrain DNA Expert", "scripts/stage15_transfer_reproduction/06_pretrain_dna_expert.py"),
    ("Step 07: Joint Multi-Task Pretraining", "scripts/stage15_transfer_reproduction/07_joint_multitask_pretraining.py"),
    ("Step 08: Transfer and Fine-Tune", "scripts/stage15_transfer_reproduction/08_transfer_and_finetune.py"),
    ("Step 09: Meta-Ensemble and Routing", "scripts/stage15_transfer_reproduction/09_meta_ensemble_and_routing.py"),
    ("Step 10: Champion Gate & Safety Stacking", "scripts/stage15_transfer_reproduction/10_champion_gate_and_safety.py"),
    ("Step 11: Primary Ablation Matrix", "scripts/stage15_transfer_reproduction/11_primary_ablation_matrix.py"),
    ("Step 12: Paired Bootstrap & Errors", "scripts/stage15_transfer_reproduction/12_paired_bootstrap_and_errors.py"),
    ("Step 13: Final Report and Decision", "scripts/stage15_transfer_reproduction/13_final_report_and_decision.py"),
]


def main():
    print("=" * 80)
    print("STARTING FULL STAGE 15 END-TO-END PIPELINE EXECUTION")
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
    print(f"STAGE 15 PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
