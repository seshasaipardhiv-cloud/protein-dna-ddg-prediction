"""
Master Pipeline Orchestrator for Stage 28:
Measurement-Graph Deconvolution + Latent Affinity Distillation + Source-Conditioned Observation Model
Runs all steps 00 through 16 sequentially.
"""

import sys
import subprocess
import time

STEPS = [
    ("00_verify_baselines.py", "Verify Stage 26 Baseline & Benchmark Data"),
    ("01_build_observation_graph.py", "Build Non-Benchmark Observation Graph"),
    ("02_fit_hierarchical_latent_affinity.py", "Fit Hierarchical Latent Affinity & Replicate Deconvolution"),
    ("03_run_diagnostic_holdouts.py", "Run Leave-Source-Out & Leave-Mutation-Group-Out Diagnostics"),
    ("04_train_structure_to_latent_folds.py", "Train Inductive Structure-to-Latent Models (5-Fold CV)"),
    ("05_generate_grouped_oof_predictions.py", "Generate Grouped OOF Predictions & Evaluate Decoders"),
    ("06_fit_global_observation_calibration.py", "Fit Out-of-Fold Global Observation Calibration"),
    ("07_audit_stage28_information_flow.py", "Audit Information Flow & Target Barriers"),
    ("08_freeze_stage28_configuration.py", "Freeze Stage 28 Configuration"),
    ("09_generate_benchmark_predictions.py", "Generate Benchmark Predictions & Ablations"),
    ("10_run_benchmark.py", "Evaluate Benchmark & Enforce Promotion Safety Gate"),
    ("11_run_statistical_tests.py", "Run Paired Bootstrap & Permutation Tests"),
    ("12_run_negative_controls.py", "Evaluate Negative Controls"),
    ("13_run_complex_and_subgroup_analysis.py", "Evaluate 93 Complexes & Subgroups"),
    ("14_run_leakage_and_reproducibility.py", "Run Multi-Seed Reproducibility & Leakage Audits"),
    ("15_generate_visualizations.py", "Generate All 20 Required Publication Visualizations"),
    ("16_generate_final_report.py", "Compile Final Scientific Report & Walkthrough"),
]

def main():
    print("=" * 80)
    print("STAGE 28 MASTER PIPELINE ORCHESTRATION")
    print("=" * 80)
    t0 = time.time()

    for script, description in STEPS:
        print(f"\n[RUNNING] {script} - {description}")
        step_t0 = time.time()
        cmd = [sys.executable, f"scripts/stage28_measurement_deconvolution/{script}"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        step_elapsed = time.time() - step_t0

        if res.returncode != 0:
            print(f"[FAILED] {script} failed with return code {res.returncode}")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(res.returncode)
        else:
            print(f"[SUCCESS] {script} completed in {step_elapsed:.1f}s")
            # print last 3 lines of output
            lines = [l for l in res.stdout.strip().split("\n") if l.strip()]
            for l in lines[-3:]:
                print(f"  > {l}")

    total_elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print(f"STAGE 28 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.1f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
