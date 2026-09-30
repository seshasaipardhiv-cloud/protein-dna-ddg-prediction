"""
Stage 24 Master Pipeline Runner
===============================
Executes all Stage 24 steps sequentially from 00 to 34:
  00. Verify Stage 23 Prerequisites
  01. Verify Current Champion
  02. Verify Frozen Benchmark
  03. Verify Mutation Type Labels
  04. Rebuild Protein Pairwise Dataset
  05. Rebuild DNA Pairwise Dataset
  06. Train Protein Pairwise Encoder
  07. Train DNA Pairwise Encoder
  08. Generate Protein Pairwise Signal
  09. Generate DNA Pairwise Signal
  10. Build Raw Pairwise Features
  11. Build Z-Score Pairwise Features
  12. Build Robust Z-Score Features
  13. Build Rank Pairwise Features
  14. Build Percentile Pairwise Features
  15. Fit Protein Global Alpha
  16. Fit DNA Global Alpha
  17. Fit Hierarchical Alpha
  18. Generate Grouped OOF Models
  19. Evaluate OOF Models
  20. Build Partner Shared Model
  21. Build Partner Specific Model
  22. Build Partial Pooling Model
  23. Freeze Stage 24 Configuration
  24. Generate Benchmark Predictions
  25. Run Benchmark
  26. Run Bootstrap
  27. Run Permutation Test
  28. Run Negative Controls
  29. Run Partner Analysis
  30. Run Failure Analysis
  31. Run Leakage Audit
  32. Run Reproducibility
  33. Generate Visualizations
  34. Generate Final Report
"""

import os
import sys
import time
import subprocess

SCRIPTS = [
    "00_verify_stage23.py",
    "01_verify_current_champion.py",
    "02_verify_frozen_benchmark.py",
    "03_verify_mutation_type_labels.py",
    "04_rebuild_protein_pairwise_dataset.py",
    "05_rebuild_dna_pairwise_dataset.py",
    "06_train_protein_pairwise_encoder.py",
    "07_train_dna_pairwise_encoder.py",
    "08_generate_protein_pairwise_signal.py",
    "09_generate_dna_pairwise_signal.py",
    "10_build_raw_pairwise_features.py",
    "11_build_zscore_pairwise_features.py",
    "12_build_robust_pairwise_features.py",
    "13_build_rank_pairwise_features.py",
    "14_build_percentile_pairwise_features.py",
    "15_fit_protein_global_alpha.py",
    "16_fit_dna_global_alpha.py",
    "17_fit_hierarchical_alpha.py",
    "18_generate_grouped_oof_models.py",
    "19_evaluate_oof_models.py",
    "20_build_partner_shared_model.py",
    "21_build_partner_specific_model.py",
    "22_build_partial_pooling_model.py",
    "23_freeze_stage24_configuration.py",
    "24_generate_benchmark_predictions.py",
    "25_run_benchmark.py",
    "26_run_bootstrap.py",
    "27_run_permutation_test.py",
    "28_run_negative_controls.py",
    "29_run_partner_analysis.py",
    "30_run_failure_analysis.py",
    "31_run_leakage_audit.py",
    "32_run_reproducibility.py",
    "33_generate_visualizations.py",
    "34_generate_final_report.py"
]

def main():
    start_total = time.time()
    print("=" * 80)
    print("STARTING COMPLETE STAGE 24 EXECUTION PIPELINE")
    print("=" * 80)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable

    for idx, script_name in enumerate(SCRIPTS):
        script_path = os.path.join(base_dir, script_name)
        assert os.path.exists(script_path), f"Script not found: {script_path}"

        print(f"\n[{idx+1:02d}/{len(SCRIPTS):02d}] RUNNING: {script_name} ...")
        t0 = time.time()
        res = subprocess.run([python_exe, script_path], cwd=os.path.abspath(os.path.join(base_dir, "../..")))
        elapsed = time.time() - t0

        if res.returncode != 0:
            print(f"FAILED: {script_name} with exit code {res.returncode}")
            sys.exit(res.returncode)

        print(f"COMPLETED: {script_name} in {elapsed:.2f}s")

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 24 PIPELINE SUCCESSFULLY FINISHED IN {total_time:.2f}s")
    print("=" * 80)

    # Read and print final result
    result_path = "results/stage24/STAGE24_RESULT.txt"
    if os.path.exists(result_path):
        with open(result_path) as fp:
            print(fp.read())

if __name__ == "__main__":
    main()
