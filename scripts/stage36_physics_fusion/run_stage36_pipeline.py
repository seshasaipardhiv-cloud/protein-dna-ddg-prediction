"""
Stage 36 Master Pipeline Runner
===============================
Executes the full Stage 36 scientific pipeline end-to-end:
  Step 01: Verify Stage 35 Baseline
  Step 02: Reproduce Stage 35 Ablation S
  Step 03: Build Strict Stage 35 OOF Residuals
  Step 04: Train Channel A (Graph Shells + Physicochemistry)
  Step 05: Train Channel B (Hydrogen-Bond Disruption)
  Step 06: Fit Nested OOF Coefficients (5 Folds x 5 Seeds)
  Step 07: Evaluate Core Ablation Matrix (A through P)
  Step 08: Run 5-Fold GroupKFold Cross-Validation
  Step 09: Run Final Benchmark & Freeze Delivered Candidate
  Step 10: Run Statistical Rigor (2000 Bootstrap, 10000 Permutations, 93-Complex Analysis)
  Step 11: Run Critical Negative Controls
  Step 12: Audit Forensic Leakage & Information Flow
  Step 13: Generate All 20 Publication-Quality Diagnostic Figures
  Step 14: Generate Comprehensive Scientific Final Report
"""

import os
import sys
import subprocess
import time


STEPS = [
    ("Step 01: Verify Stage 35 Baseline", "scripts/stage36_physics_fusion/verify_stage35.py"),
    ("Step 02: Reproduce Stage 35 Ablation S", "scripts/stage36_physics_fusion/reproduce_ablation_s.py"),
    ("Step 03: Build Stage 35 OOF Residuals", "scripts/stage36_physics_fusion/build_oof_residuals.py"),
    ("Step 04: Train Channel A", "scripts/stage36_physics_fusion/train_channel_a.py"),
    ("Step 05: Train Channel B", "scripts/stage36_physics_fusion/train_channel_b.py"),
    ("Step 06: Fit Nested OOF Coefficients", "scripts/stage36_physics_fusion/fit_nested_coefficients.py"),
    ("Step 07: Run Core Ablation Matrix", "scripts/stage36_physics_fusion/run_ablation_matrix.py"),
    ("Step 08: Run 5-Fold GroupKFold CV", "scripts/stage36_physics_fusion/run_group_cv.py"),
    ("Step 09: Run Final Benchmark Evaluation", "scripts/stage36_physics_fusion/run_benchmark.py"),
    ("Step 10: Run Statistics & Complex Analysis", "scripts/stage36_physics_fusion/run_statistics.py"),
    ("Step 11: Run Critical Negative Controls", "scripts/stage36_physics_fusion/run_negative_controls.py"),
    ("Step 12: Audit Forensic Leakage", "scripts/stage36_physics_fusion/audit_stage36_leakage.py"),
    ("Step 13: Generate 20 Diagnostic Figures", "scripts/stage36_physics_fusion/generate_visualizations.py"),
    ("Step 14: Generate Final Scientific Report", "scripts/stage36_physics_fusion/generate_final_report.py"),
]


def main():
    print("=" * 80)
    print("STARTING STAGE 36 MASTER PIPELINE EXECUTION")
    print("=" * 80)
    start_total = time.time()

    for idx, (title, script) in enumerate(STEPS, start=1):
        print(f"\n[{idx}/{len(STEPS)}] Running {title} ({script})...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script], check=True)
        elapsed = time.time() - t0
        print(f"✓ {title} finished successfully in {elapsed:.1f}s.")

    total_elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 36 MASTER PIPELINE COMPLETE IN {total_elapsed:.1f}s!")
    print("=" * 80)


if __name__ == '__main__':
    main()
