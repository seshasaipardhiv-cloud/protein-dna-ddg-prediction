"""
Stage 23 Master Pipeline Runner
===============================
Sequentially executes steps 00 through 30 of the Stage 23 workflow:
  00. Verify Stage 21 artifacts
  01. Verify historical champion
  02. Verify frozen benchmark
  03. Verify Stage 21 alpha=0.15 diagnostic
  04. Rebuild champion OOF predictions & residuals
  05. Rebuild pairwise OOF & benchmark signals
  06. Build pairwise residual dataset
  07. Fit OOF-optimal global alpha*
  08. Fit foldwise alpha & shrinkage
  09. Fit global linear corrections on OOF
  10. Fit monotonic spline correction
  11. Fit isotonic correction
  12. Fit low-capacity GAM correction
  13. Fit piecewise linear correction
  14. Compare correction functions on OOF
  15. Build orthogonal pairwise features
  16. Fit secondary correction & 2D surface
  17. Generate grouped OOF predictions
  18. Evaluate OOF models & select primary architecture
  19. Freeze Stage 23 configuration
  20. Generate benchmark predictions
  21. Run benchmark evaluation & build ablation matrix
  22. Run 2,000 paired bootstrap resamples
  23. Run 10,000 paired permutation test
  24. Run negative controls evaluation
  25. Run complex-level sign test & subgroup analysis
  26. Run error concentration & correction distribution
  27. Run 8-channel zero-leakage forensic audit
  28. Run multi-seed reproducibility audit
  29. Generate 14 publication visualizations
  30. Generate final report, predictions CSV & verdict
"""

import os
import sys
import time
import subprocess

def run_step(script_name: str, step_num: int):
    script_path = os.path.join(os.path.dirname(__file__), script_name)
    print("\n" + "#" * 80)
    print(f"RUNNING STEP {step_num:02d}: {script_name}")
    print("#" * 80)

    start = time.time()
    res = subprocess.run([sys.executable, script_path], cwd=os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
    elapsed = time.time() - start

    if res.returncode != 0:
        print(f"\n[ERROR] Step {step_num:02d} ({script_name}) failed with exit code {res.returncode}")
        sys.exit(res.returncode)

    print(f"[SUCCESS] Step {step_num:02d} completed in {elapsed:.1f}s.")

def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 23 CALIBRATION PIPELINE")
    print("=" * 80)

    pipeline_scripts = [
        ("00_verify_stage21_artifacts.py", 0),
        ("01_verify_historical_champion.py", 1),
        ("02_verify_frozen_benchmark.py", 2),
        ("03_verify_stage21_alpha015_diagnostic.py", 3),
        ("04_rebuild_champion_oof.py", 4),
        ("05_rebuild_pairwise_oof.py", 5),
        ("06_build_pairwise_residual_dataset.py", 6),
        ("07_fit_oof_optimal_alpha.py", 7),
        ("08_fit_foldwise_alpha.py", 8),
        ("09_fit_global_linear_correction.py", 9),
        ("10_fit_monotonic_spline_correction.py", 10),
        ("11_fit_isotonic_correction.py", 11),
        ("12_fit_low_capacity_gam_correction.py", 12),
        ("13_fit_piecewise_linear_correction.py", 13),
        ("14_compare_correction_functions.py", 14),
        ("15_build_orthogonal_pairwise_features.py", 15),
        ("16_fit_optional_secondary_correction.py", 16),
        ("17_generate_grouped_oof_predictions.py", 17),
        ("18_evaluate_oof_models.py", 18),
        ("19_freeze_stage23_configuration.py", 19),
        ("20_generate_benchmark_predictions.py", 20),
        ("21_run_benchmark.py", 21),
        ("22_run_bootstrap.py", 22),
        ("23_run_permutation_test.py", 23),
        ("24_run_negative_controls.py", 24),
        ("25_run_complex_analysis.py", 25),
        ("26_run_failure_analysis.py", 26),
        ("27_run_leakage_audit.py", 27),
        ("28_run_reproducibility.py", 28),
        ("29_generate_visualizations.py", 29),
        ("30_generate_final_report.py", 30)
    ]

    total_start = time.time()
    for script_name, step_num in pipeline_scripts:
        run_step(script_name, step_num)

    total_time = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"STAGE 23 PIPELINE COMPLETE IN {total_time:.1f}s WITH ZERO ERRORS.")
    print("=" * 80)

if __name__ == "__main__":
    main()
