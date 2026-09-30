"""
Stage 42: Master Pipeline Runner
================================
Orchestrates the entire Stage 42 execution pipeline from Phase A through Phase D:
  Step 01: audit_paper_dataset.py
  Step 02: build_pda_features.py
  Step 03: train_linear.py, train_ridge.py, train_xgboost.py
  Step 04: run_paper_cv.py
  Step 05: run_complex_cv.py
  Step 06: run_loco.py
  Step 07: run_benchmark.py
  Step 08: run_ablation.py
  Step 09: run_residual_stack.py
  Step 10: run_negative_controls.py
  Step 11: run_statistics.py
  Step 12: audit_stage42_leakage.py
  Step 13: generate_visualizations.py
  Step 14: generate_final_report.py
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("Step 01: Audit Paper Dataset", "scripts/stage42_pda_mutpred_parity/audit_paper_dataset.py"),
    ("Step 02: Build PDA Features", "scripts/stage42_pda_mutpred_parity/build_pda_features.py"),
    ("Step 03A: Train Linear Model", "scripts/stage42_pda_mutpred_parity/train_linear.py"),
    ("Step 03B: Train Ridge Model", "scripts/stage42_pda_mutpred_parity/train_ridge.py"),
    ("Step 03C: Train XGBoost Model", "scripts/stage42_pda_mutpred_parity/train_xgboost.py"),
    ("Step 04: Paper Parity CV", "scripts/stage42_pda_mutpred_parity/run_paper_cv.py"),
    ("Step 05: Complex Group CV", "scripts/stage42_pda_mutpred_parity/run_complex_cv.py"),
    ("Step 06: Leave-One-Complex-Out CV", "scripts/stage42_pda_mutpred_parity/run_loco.py"),
    ("Step 07: Zero-Shot Benchmark Transfer", "scripts/stage42_pda_mutpred_parity/run_benchmark.py"),
    ("Step 08: Feature Ablations & Representations", "scripts/stage42_pda_mutpred_parity/run_ablation.py"),
    ("Step 09: Residual Stacking & Post-Parity Improvements", "scripts/stage42_pda_mutpred_parity/run_residual_stack.py"),
    ("Step 10: Negative Controls & Placebos", "scripts/stage42_pda_mutpred_parity/run_negative_controls.py"),
    ("Step 11: Statistical Inference & Promotion Decision", "scripts/stage42_pda_mutpred_parity/run_statistics.py"),
    ("Step 12: Data Leakage Audit", "scripts/stage42_pda_mutpred_parity/audit_stage42_leakage.py"),
    ("Step 13: Generate Visualizations", "scripts/stage42_pda_mutpred_parity/generate_visualizations.py"),
    ("Step 14: Compile Final Reports", "scripts/stage42_pda_mutpred_parity/generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 42 COMPLETE MASTER PIPELINE EXECUTION")
    print("=" * 80)
    start_total = time.time()

    for idx, (name, script) in enumerate(STEPS, start=1):
        print(f"\n>>> [{idx}/{len(STEPS)}] Running {name} ({script})...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script], check=True)
        elapsed = time.time() - t0
        print(f">>> Finished {name} in {elapsed:.2f}s")

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 42 MASTER PIPELINE SUCCESSFULLY COMPLETED in {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
