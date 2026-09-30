"""
Stage 26 - Master Pipeline Runner
=================================
Orchestrates the entire Stage 26 pipeline end-to-end:
  - Steps 00 to 02: Verification & Baseline Controls
  - Steps 03 to 06: Local Interaction Graphs, Graph Differences & Event Representation
  - Steps 07 to 12: Six Physical Specialist Input Fields
  - Steps 13 to 16: Counterfactuals & Mechanism Prototypes
  - Steps 17 to 23: Multi-Objective Invariant & Mechanism Model Training (5 Folds)
  - Steps 24 to 26: OOF Aggregation, Global Beta Fit & Configuration Freeze
  - Steps 27 to 28: Official Benchmark Prediction & Evaluation
  - Steps 29 to 39: Bootstrap, Permutation, Controls, Invariance, Leakage Audit & Reproducibility
  - Steps 40 to 41: Visualizations & Comprehensive Reporting
"""

import os
import sys
import subprocess
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PIPELINE_STEPS = [
    "00_verify_stage25_champion.py",
    "01_verify_frozen_benchmark.py",
    "02_verify_stage25_controls.py",
    "03_build_local_wt_graphs.py",
    "04_build_local_mut_graphs.py",
    "05_build_graph_difference.py",
    "06_build_interaction_change_events.py",
    "07_build_electrostatic_field.py",
    "08_build_hbond_field.py",
    "09_build_packing_field.py",
    "10_build_stacking_field.py",
    "11_build_solvation_field.py",
    "12_build_conformation_field.py",
    "13_build_counterfactual_interaction_removals.py",
    "14_build_counterfactual_interaction_restorations.py",
    "15_build_mechanism_signature.py",
    "16_build_mechanism_prototypes.py",
    "17_train_mechanism_encoder_folds.py",
    "18_train_mechanism_contrastive_learning.py",
    "19_train_complex_adversarial_invariance.py",
    "20_train_assay_adversarial_invariance.py",
    "21_train_dro_mechanism_model.py",
    "22_build_mechanism_pairwise_loss.py",
    "23_train_mechanism_reconstruction.py",
    "24_generate_grouped_oof_mechanism_predictions.py",
    "25_fit_global_residual_correction.py",
    "26_freeze_stage26_configuration.py",
    "27_generate_benchmark_predictions.py",
    "28_run_benchmark.py",
    "29_run_bootstrap.py",
    "30_run_permutation_test.py",
    "31_run_negative_controls.py",
    "32_run_counterfactual_validation.py",
    "33_run_invariance_probes.py",
    "34_run_complex_swap_tests.py",
    "35_run_complex_analysis.py",
    "36_run_protein_dna_analysis.py",
    "37_run_error_concentration.py",
    "38_run_leakage_audit.py",
    "39_run_reproducibility.py",
    "40_generate_visualizations.py",
    "41_generate_final_report.py"
]

def run_pipeline():
    print("=" * 80)
    print("STAGE 26 — MASTER PIPELINE EXECUTION (STEPS 00 TO 41)")
    print("=" * 80)
    start_total = time.time()

    py_exe = sys.executable

    for step_script in PIPELINE_STEPS:
        script_path = os.path.join(SCRIPT_DIR, step_script)
        if not os.path.exists(script_path):
            raise FileNotFoundError(f"Missing required pipeline step: {script_path}")

        t0 = time.time()
        print(f"\n>>> Running: {step_script} ...")
        cmd = [py_exe, script_path]
        res = subprocess.run(cmd, cwd=os.path.abspath(os.path.join(SCRIPT_DIR, "../..")))
        elapsed = time.time() - t0

        if res.returncode != 0:
            print(f"FAILED: {step_script} exited with error code {res.returncode}")
            sys.exit(res.returncode)

        print(f">>> Completed {step_script} in {elapsed:.1f}s")

    total_elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 26 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.1f}s")
    print("=" * 80)

if __name__ == '__main__':
    run_pipeline()
