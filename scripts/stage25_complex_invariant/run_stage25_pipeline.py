"""
Stage 25 - Master Pipeline Orchestrator
=======================================
Runs all Stage 25 pipeline steps end-to-end:
  00. Verify Stage 24 Artifacts
  01. Verify Current Working Champion
  02. Verify Frozen Benchmark & Strict Isolation
  03. Build Unified Feature Datasets
  04. Build Cross-Complex Mutation Pairs
  05. Train Invariant Encoders Across 5 Folds
  06. Evaluate Invariance Probes & Orthogonality
  07. Run Mutation Preservation Test
  08. Run Complex Swap Diagnostic Test
  09. Fit Global Beta from OOF Residuals
  10. Build & Evaluate Ablation Models
  11. Freeze Stage 25 Configuration
  12. Generate Benchmark Predictions
  13. Run Benchmark Evaluation & Safety Gate
  14. Paired Bootstrap Statistical Testing
  15. Permutation Test
  16. Negative Controls Evaluation
  17. Complex-Level & Failure Analysis
  18. Protein vs DNA Subgroup Analysis
  19. Error Concentration Analysis
  20. Forensic Leakage Audit
  21. Multi-Seed Reproducibility Analysis
  22. Generate All 14 Visualizations
  23. Generate Final Report & Walkthrough
"""

import os
import sys
import time
import subprocess

PIPELINE_STEPS = [
    ("Step 00: Verify Stage 24", "00_verify_stage24.py"),
    ("Step 01: Verify Working Champion", "01_verify_working_champion.py"),
    ("Step 02: Verify Frozen Benchmark", "02_verify_frozen_benchmark.py"),
    ("Step 03: Build Stage 25 Features", "03_build_stage25_features.py"),
    ("Step 04: Build Cross-Complex Pairs", "04_build_cross_complex_pairs.py"),
    ("Step 05: Train Invariant Encoder Folds", "05_train_invariant_encoder_folds.py"),
    ("Step 06: Evaluate Invariance Probes", "06_evaluate_invariance_probes.py"),
    ("Step 07: Mutation Preservation Test", "07_run_mutation_preservation_test.py"),
    ("Step 08: Complex Swap Diagnostic", "08_run_complex_swap_test.py"),
    ("Step 09: Fit Global Beta", "09_fit_global_beta.py"),
    ("Step 10: Build Ablation Models", "10_build_ablation_models.py"),
    ("Step 11: Freeze Configuration", "11_freeze_stage25_configuration.py"),
    ("Step 12: Generate Benchmark Predictions", "12_generate_benchmark_predictions.py"),
    ("Step 13: Run Benchmark & Safety Gate", "13_run_benchmark.py"),
    ("Step 14: Paired Bootstrap Testing", "14_run_bootstrap.py"),
    ("Step 15: Permutation Testing", "15_run_permutation_test.py"),
    ("Step 16: Negative Controls", "16_run_negative_controls.py"),
    ("Step 17: Complex & Failure Analysis", "17_run_complex_analysis.py"),
    ("Step 18: Protein vs DNA Analysis", "18_run_protein_dna_analysis.py"),
    ("Step 19: Error Concentration", "19_run_error_concentration.py"),
    ("Step 20: Forensic Leakage Audit", "20_run_leakage_audit.py"),
    ("Step 21: Multi-Seed Reproducibility", "21_run_reproducibility.py"),
    ("Step 22: Generate 14 Visualizations", "22_generate_visualizations.py"),
    ("Step 23: Final Scientific Report", "23_generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 25 PIPELINE EXECUTION")
    print("=" * 80)
    start_total = time.time()
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable

    for name, script_name in PIPELINE_STEPS:
        script_path = os.path.join(scripts_dir, script_name)
        print(f"\n>>> Running {name} ({script_name})...")
        t0 = time.time()
        res = subprocess.run([python_exe, script_path], check=False)
        elapsed = time.time() - t0
        if res.returncode != 0:
            print(f"!!! Error in {script_name}! Exited with code {res.returncode}")
            sys.exit(res.returncode)
        print(f">>> {name} completed in {elapsed:.2f}s (Exit code 0).")

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 25 PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.2f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
