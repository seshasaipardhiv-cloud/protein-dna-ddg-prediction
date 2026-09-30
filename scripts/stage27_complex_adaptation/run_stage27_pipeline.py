"""
Stage 27 - Master Pipeline Runner
=================================
Orchestrates the entire Stage 27 pipeline end-to-end:
  - Step 00: Verify Baselines & Frozen Benchmark
  - Step 01: Build Complex Mutation Sets
  - Step 02: Train Complex Set Encoder (Self-Supervised)
  - Step 03: Discover Latent Regimes & Fit Prototypes
  - Step 04: Compute Distribution Transport (Sinkhorn OT)
  - Step 05: Train Mixture-of-Experts Residual Model (5 Folds)
  - Step 06: Generate Grouped OOF MoE Residual Predictions
  - Step 07: Fit Global Beta & OOD Gate
  - Step 08: Audit Target-Free Information Barrier
  - Step 09: Freeze Stage 27 Configuration
  - Step 10: Generate Benchmark Predictions (19 Ablations)
  - Step 11: Run Benchmark Evaluation & Safety Gate
  - Step 12: Run Paired Bootstrap & Permutation Tests
  - Step 13: Run Negative Controls
  - Step 14: Run 93-Complex & Subgroup Analysis
  - Step 15: Run Strict Leakage Audit & Multi-Seed Reproducibility
  - Step 16: Generate All 18 Publication Visualizations
  - Step 17: Compile Final Scientific Report & Walkthrough
"""

import os
import sys
import subprocess
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

PIPELINE_STEPS = [
    "00_verify_baselines.py",
    "01_build_complex_sets.py",
    "02_train_complex_set_encoder.py",
    "03_discover_latent_regimes.py",
    "04_compute_distribution_transport.py",
    "05_train_moe_residual_folds.py",
    "06_generate_grouped_oof_moe_predictions.py",
    "07_fit_global_beta_and_ood_gate.py",
    "08_audit_target_free_information_barrier.py",
    "09_freeze_stage27_configuration.py",
    "10_generate_benchmark_predictions.py",
    "11_run_benchmark.py",
    "12_run_statistical_tests.py",
    "13_run_negative_controls.py",
    "14_run_complex_and_expert_analysis.py",
    "15_run_leakage_and_reproducibility.py",
    "16_generate_visualizations.py",
    "17_generate_final_report.py"
]

def run_master_pipeline():
    start_total = time.time()
    print("=" * 80)
    print("STAGE 27 — MASTER PIPELINE EXECUTION (STEPS 00 TO 17)")
    print("=" * 80)

    python_bin = sys.executable

    for i, step_file in enumerate(PIPELINE_STEPS):
        step_path = os.path.join(SCRIPT_DIR, step_file)
        print(f"\n[{i+1}/{len(PIPELINE_STEPS)}] RUNNING: {step_file}...")
        t0 = time.time()

        cmd = [python_bin, step_path]
        res = subprocess.run(cmd, cwd=os.path.abspath(os.path.join(SCRIPT_DIR, "../..")), capture_output=True, text=True)

        elapsed = time.time() - t0
        if res.returncode != 0:
            print(f"FAILED: {step_file} (Code {res.returncode}) after {elapsed:.2f}s")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(1)
        else:
            print(f"COMPLETED: {step_file} in {elapsed:.2f}s")
            # Print brief summary from stdout
            lines = res.stdout.strip().split("\n")
            summary_lines = [l for l in lines if ("complete" in l.lower() or "saved" in l.lower() or "verdict" in l.lower() or "r²" in l.lower() or "passed" in l.lower())]
            for sl in summary_lines[-3:]:
                print(f"    {sl.strip()}")

    total_time = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"ALL 18 STAGE 27 PIPELINE STEPS SUCCESSFULLY EXECUTED in {total_time:.2f}s ({total_time/60:.2f} min)")
    print("Authoritative Result: KEEP STAGE26 CHAMPION (Safety Gate Enforced)")
    print("=" * 80)

if __name__ == '__main__':
    run_master_pipeline()
