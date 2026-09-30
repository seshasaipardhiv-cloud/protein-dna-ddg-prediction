"""
Stage 22 - Master Pipeline Runner
=================================
Executes all 29 validation scripts in sequence:
  00. Verify Stage 21 champion
  01. Verify frozen benchmark
  02. Verify Stage 21 reproducibility
  03. Verify Stage 21 champion predictions
  04. Rebuild pairwise state
  05. Build pairwise reliability features
  06. Build champion uncertainty features
  07. Build mutation context features
  08. Build complex context features
  09. Build OOF adaptive alpha dataset
  10. Train alpha gate
  11. Train shrinkage model
  12. Train orthogonal residual model
  13. Generate grouped OOF adaptive predictions
  14. Evaluate OOF adaptive field
  15. Freeze Stage 22 configuration before benchmark evaluation
  16. Generate benchmark alpha features
  17. Generate benchmark predictions
  18. Generate final Stage 22 & Section 30 ablation matrix
  19. Run bootstrap
  20. Run permutation test
  21. Run negative controls
  22. Run leakage audit
  23. Run reproducibility
  24. Run failure analysis
  25. Run alpha analysis
  26. Run complex analysis
  27. Generate visualizations
  28. Generate final report
"""

import os
import sys
import subprocess
import time

def run_step(step_num: int, script_name: str):
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    print("\n" + "#" * 80)
    print(f"RUNNING STEP {step_num:02d}: {script_name}")
    print("#" * 80)

    t0 = time.time()
    cmd = [sys.executable, script_path]
    result = subprocess.run(cmd, capture_output=False, text=True)
    dt = time.time() - t0

    if result.returncode != 0:
        print(f"\n[ERROR] Step {step_num:02d} ({script_name}) failed with exit code {result.returncode} in {dt:.1f}s!")
        sys.exit(result.returncode)

    print(f"[SUCCESS] Step {step_num:02d} completed in {dt:.1f}s.")

def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 22 ADAPTIVE PAIRWISE FIELD PIPELINE")
    print("=" * 80)
    start_total = time.time()

    steps = [
        (0, "00_verify_stage21_champion.py"),
        (1, "01_verify_frozen_benchmark.py"),
        (2, "02_verify_stage21_reproducibility.py"),
        (3, "03_verify_stage21_champion_predictions.py"),
        (4, "04_rebuild_pairwise_state.py"),
        (5, "05_build_pairwise_reliability_features.py"),
        (6, "06_build_champion_uncertainty_features.py"),
        (7, "07_build_mutation_context_features.py"),
        (8, "08_build_complex_context_features.py"),
        (9, "09_build_oof_adaptive_alpha_dataset.py"),
        (10, "10_train_alpha_gate.py"),
        (11, "11_train_shrinkage_model.py"),
        (12, "12_train_orthogonal_residual_model.py"),
        (13, "13_generate_grouped_oof_adaptive_predictions.py"),
        (14, "14_evaluate_oof_adaptive_field.py"),
        (15, "15_freeze_stage22_configuration.py"),
        (16, "16_generate_benchmark_alpha_features.py"),
        (17, "17_generate_benchmark_predictions.py"),
        (18, "18_generate_final_stage22.py"),
        (19, "19_run_bootstrap.py"),
        (20, "20_run_permutation_test.py"),
        (21, "21_run_negative_controls.py"),
        (22, "22_run_leakage_audit.py"),
        (23, "23_run_reproducibility.py"),
        (24, "24_run_failure_analysis.py"),
        (25, "25_run_alpha_analysis.py"),
        (26, "26_run_complex_analysis.py"),
        (27, "27_generate_visualizations.py"),
        (28, "28_generate_final_report.py")
    ]

    for step_num, script_name in steps:
        run_step(step_num, script_name)

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 22 PIPELINE COMPLETE IN {total_time:.1f}s WITH ZERO ERRORS.")
    print("=" * 80)

if __name__ == "__main__":
    main()
