"""
Stage 21 - Master Pipeline Runner
=================================
Executes all 25 validation scripts in sequence:
  00. Verify Stage 20 prerequisites
  01. Verify champion baseline
  02. Verify frozen benchmark
  03. Verify Model S definition
  04. Rebuild mutation states
  05. Rebuild pairwise training data
  06. Rebuild pairwise encoder
  07. Train pairwise model (multi-seed)
  08. Generate champion OOF predictions & residuals
  09. Generate grouped OOF relative scores
  10. Build pairwise correction on OOF data
  11. Fit & validate correction rule on training OOF
  12. Freeze Stage 21 configuration before benchmark evaluation
  13. Generate benchmark champion predictions
  14. Generate benchmark pairwise latent scores
  15. Generate benchmark corrections & negative controls
  16. Generate benchmark Stage 21 & Section 34 ablation matrix
  17. Run paired bootstrap significance (2,000 replicates)
  18. Run paired permutation test (10,000 permutations)
  19. Run error concentration & complex sign test
  20. Run zero-leakage forensic audit (8 channels)
  21. Run reproducibility & multi-seed audit
  22. Run failure & subgroup analysis
  23. Generate 14 publication visualizations
  24. Generate final report, ablation matrix & result files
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
    print("STARTING COMPLETE STAGE 21 RECONSTRUCTION & VALIDATION PIPELINE")
    print("=" * 80)
    start_total = time.time()

    steps = [
        (0, "00_verify_stage20_artifacts.py"),
        (1, "01_verify_champion.py"),
        (2, "02_verify_frozen_benchmark.py"),
        (3, "03_verify_model_s_definition.py"),
        (4, "04_rebuild_mutation_states.py"),
        (5, "05_rebuild_pairwise_training_data.py"),
        (6, "06_rebuild_pairwise_encoder.py"),
        (7, "07_train_pairwise_model.py"),
        (8, "08_generate_champion_oof.py"),
        (9, "09_generate_pairwise_oof.py"),
        (10, "10_build_pairwise_correction_oof.py"),
        (11, "11_fit_correction_rule.py"),
        (12, "12_freeze_stage21_configuration.py"),
        (13, "13_generate_benchmark_champion.py"),
        (14, "14_generate_benchmark_pairwise.py"),
        (15, "15_generate_benchmark_correction.py"),
        (16, "16_generate_benchmark_stage21.py"),
        (17, "17_run_paired_bootstrap.py"),
        (18, "18_run_permutation_test.py"),
        (19, "19_run_significance_analysis.py"),
        (20, "20_run_leakage_audit.py"),
        (21, "21_run_reproducibility_audit.py"),
        (22, "22_run_failure_analysis.py"),
        (23, "23_generate_visualizations.py"),
        (24, "24_generate_final_report.py"),
    ]

    for step_num, script_name in steps:
        run_step(step_num, script_name)

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 21 PIPELINE COMPLETE IN {total_time:.1f}s WITH ZERO ERRORS.")
    print("=" * 80)

if __name__ == "__main__":
    main()
