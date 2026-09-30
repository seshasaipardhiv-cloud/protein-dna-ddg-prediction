"""
Stage 18 Master Pipeline Runner: Next-Generation Protein-DNA ΔΔG Engine
========================================================================
Per Stage 18 Requirements:
  Executes all 24 steps end-to-end synchronously:
    00: Verify Stage 18 Prerequisites
    01: Verify Champion Baseline
    02: Verify Frozen Benchmark
    03: Ingest & Verify Stage 16 Pools
    04: Build WT->MUT Transformation Features
    05: Build Mutation Mechanism Feature Channels
    06: Build Local Geometry Embeddings
    07: Configure 8 Mechanism Specialists
    08: Build Analog Retrieval Multi-Metric Index
    09: Build Analog Retrieval Features
    10: Build Contrastive & Pairwise Training Dataset
    11: Train Multi-Task Pairwise Encoder
    12: Train 8 Mechanism Specialists
    13: Train Contextual Analog Regressors
    14: Train Contextual Mechanism Gating Mixture
    15: Consolidate Grouped OOF & Benchmark Predictions
    16: Train Champion Fusion & Reliability Gate
    17: Frozen Zero-Shot Benchmark Evaluation
    18: Primary Ablation Matrix (19 Configurations)
    19: Paired Bootstrap Significance (2,000 Replicates)
    20: Comprehensive Automated Leakage Audit
    21: Failure Decomposition & Scientific Experiments
    22: Generate 12 Diagnostic Publication Visualizations
    23: Generate Final Scientific Report & Manifest

Usage:
  python scripts/stage18_mechanism_analog/run_stage18_pipeline.py
"""

import os
import sys
import subprocess
import time

STEPS = [
    ("Step 00: Verify Prerequisites", "scripts/stage18_mechanism_analog/00_verify_stage18_prerequisites.py"),
    ("Step 01: Verify Champion", "scripts/stage18_mechanism_analog/01_verify_champion.py"),
    ("Step 02: Verify Benchmark", "scripts/stage18_mechanism_analog/02_verify_frozen_benchmark.py"),
    ("Step 03: Ingest Pools", "scripts/stage18_mechanism_analog/03_load_stage16_pools.py"),
    ("Step 04: Build WT->MUT Pairs", "scripts/stage18_mechanism_analog/04_build_wt_mut_pairs.py"),
    ("Step 05: Build Mechanism Features", "scripts/stage18_mechanism_analog/05_build_mutation_mechanism_features.py"),
    ("Step 06: Build Local Geometry", "scripts/stage18_mechanism_analog/06_build_local_geometry_embeddings.py"),
    ("Step 07: Configure Specialists", "scripts/stage18_mechanism_analog/07_build_mechanism_specialists.py"),
    ("Step 08: Build Analog Index", "scripts/stage18_mechanism_analog/08_build_analog_index.py"),
    ("Step 09: Build Analog Features", "scripts/stage18_mechanism_analog/09_build_analog_features.py"),
    ("Step 10: Build Contrastive Dataset", "scripts/stage18_mechanism_analog/10_build_contrastive_dataset.py"),
    ("Step 11: Train Pairwise Encoder", "scripts/stage18_mechanism_analog/11_train_pairwise_encoder.py"),
    ("Step 12: Train Mechanism Models", "scripts/stage18_mechanism_analog/12_train_mechanism_models.py"),
    ("Step 13: Train Retrieval Models", "scripts/stage18_mechanism_analog/13_train_retrieval_models.py"),
    ("Step 14: Train Contextual Mixture", "scripts/stage18_mechanism_analog/14_train_contextual_mixture.py"),
    ("Step 15: Consolidate Predictions", "scripts/stage18_mechanism_analog/15_generate_grouped_oof_predictions.py"),
    ("Step 16: Train Champion Fusion", "scripts/stage18_mechanism_analog/16_train_champion_fusion.py"),
    ("Step 17: Run Benchmark", "scripts/stage18_mechanism_analog/17_run_benchmark.py"),
    ("Step 18: Primary Ablation Matrix", "scripts/stage18_mechanism_analog/18_run_ablation_matrix.py"),
    ("Step 19: Paired Bootstrap", "scripts/stage18_mechanism_analog/19_run_bootstrap.py"),
    ("Step 20: Leakage Audit", "scripts/stage18_mechanism_analog/20_run_leakage_audit.py"),
    ("Step 21: Failure Decomposition", "scripts/stage18_mechanism_analog/21_run_failure_analysis.py"),
    ("Step 22: Generate Visualizations", "scripts/stage18_mechanism_analog/22_generate_visualizations.py"),
    ("Step 23: Generate Final Report", "scripts/stage18_mechanism_analog/23_generate_final_report.py")
]


def main():
    print("=" * 80)
    print("STARTING FULL STAGE 18 MASTER PIPELINE RUNNER (24 STEPS)")
    print("=" * 80)
    start_time = time.time()
    python_exe = sys.executable

    for idx, (name, script) in enumerate(STEPS):
        print(f"\n[{idx+1}/{len(STEPS)}] Running {name} ({script})...")
        t0 = time.time()
        res = subprocess.run([python_exe, script], capture_output=True, text=True)
        elapsed = time.time() - t0

        if res.returncode != 0:
            print(f"FAILED: {name} exited with returncode {res.returncode}")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(1)
        else:
            print(f"COMPLETED: {name} in {elapsed:.1f}s")

    total_time = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"STAGE 18 FULL PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
