"""
Stage 20 - Master Pipeline Runner
=================================
Executes all 30 steps of the Stage 20 pipeline synchronously:
  00 -> 01 -> 02 -> 03 -> 04 -> 05 -> 06 -> 07 -> 08 -> 09 ->
  10 -> 11 -> 12 -> 13 -> 14 -> 15 -> 16 -> 17 -> 18 -> 19 ->
  20 -> 21 -> 22 -> 23 -> 24 -> 25 -> 26 -> 27 -> 28 -> 29
"""

import os
import sys
import time
import subprocess

STEPS = [
    "00_verify_prerequisites.py",
    "01_verify_champion.py",
    "02_verify_benchmark.py",
    "03_verify_stage19_controls.py",
    "04_build_mutation_landscape.py",
    "05_build_local_mutation_neighborhoods.py",
    "06_build_pairwise_examples.py",
    "07_build_triplet_constraints.py",
    "08_build_relative_encoder.py",
    "09_train_pairwise_rank_model.py",
    "10_train_triplet_order_model.py",
    "11_build_absolute_calibrator.py",
    "12_build_hierarchical_observation_model.py",
    "13_build_uncertainty_model.py",
    "14_generate_grouped_oof_relative.py",
    "15_generate_grouped_oof_absolute.py",
    "16_generate_grouped_oof_calibration.py",
    "17_generate_grouped_oof_observation.py",
    "18_build_champion_error_field.py",
    "19_build_complementarity_model.py",
    "20_train_final_stage20.py",
    "21_run_benchmark.py",
    "22_run_ablation_matrix.py",
    "23_run_bootstrap.py",
    "24_run_leakage_audit.py",
    "25_run_failure_analysis.py",
    "26_run_landscape_consistency.py",
    "27_run_uncertainty_calibration.py",
    "28_generate_visualizations.py",
    "29_generate_final_report.py"
]

def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 20 PIPELINE EXECUTION (30 STEPS)")
    print("=" * 80)

    start_total = time.time()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable

    for idx, step_file in enumerate(STEPS):
        step_path = os.path.join(script_dir, step_file)
        print(f"\n[{idx+1:02d}/30] Executing {step_file}...")
        t0 = time.time()

        res = subprocess.run([python_exe, step_path], check=False)
        elapsed = time.time() - t0

        if res.returncode != 0:
            print(f"\n[ERROR] Step {step_file} failed with exit code {res.returncode}")
            sys.exit(res.returncode)

        print(f"[{idx+1:02d}/30] Completed {step_file} in {elapsed:.2f}s")

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"ALL 30 STAGE 20 PIPELINE STEPS COMPLETED SUCCESSFULLY IN {total_time:.2f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
