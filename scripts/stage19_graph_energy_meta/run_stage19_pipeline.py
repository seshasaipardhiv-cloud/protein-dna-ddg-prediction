"""
Stage 19: Full Master Pipeline Runner (30 Steps Synchronous Execution)
=====================================================================
Executes Steps 00 through 29 in sequential order with timing and status checks.
"""

import os
import sys
import time
import subprocess

STEPS = [
    ("Step 00: Verify Prerequisites", "scripts/stage19_graph_energy_meta/00_verify_stage19_prerequisites.py"),
    ("Step 01: Verify Champion", "scripts/stage19_graph_energy_meta/01_verify_champion.py"),
    ("Step 02: Verify Benchmark", "scripts/stage19_graph_energy_meta/02_verify_frozen_benchmark.py"),
    ("Step 03: Verify Stage 18 Controls", "scripts/stage19_graph_energy_meta/03_verify_stage18_controls.py"),
    ("Step 04: Ingest Pools", "scripts/stage19_graph_energy_meta/04_load_training_pools.py"),
    ("Step 05: Construct WT/MUT Graphs", "scripts/stage19_graph_energy_meta/05_construct_wt_mut_graphs.py"),
    ("Step 06: Compute Graph Edits", "scripts/stage19_graph_energy_meta/06_compute_graph_edits.py"),
    ("Step 07: Compute Energy Features", "scripts/stage19_graph_energy_meta/07_compute_interaction_energy_features.py"),
    ("Step 08: Execute Sign/Unit Audit", "scripts/stage19_graph_energy_meta/08_build_energy_decomposition_targets.py"),
    ("Step 09: Build Graph Encoders", "scripts/stage19_graph_energy_meta/09_build_graph_encoder.py"),
    ("Step 10: Train Graph-Edit Model", "scripts/stage19_graph_energy_meta/10_train_graph_edit_model.py"),
    ("Step 11: Train Energy Decomposer", "scripts/stage19_graph_energy_meta/11_train_energy_decomposer.py"),
    ("Step 12: Build Complex Context", "scripts/stage19_graph_energy_meta/12_build_complex_context_encoder.py"),
    ("Step 13: Build Meta Tasks", "scripts/stage19_graph_energy_meta/13_build_complex_tasks.py"),
    ("Step 14: Train Meta-Learning Model", "scripts/stage19_graph_energy_meta/14_train_meta_learning_model.py"),
    ("Step 15: Consolidate Graph Preds", "scripts/stage19_graph_energy_meta/15_generate_grouped_oof_graph_predictions.py"),
    ("Step 16: Consolidate Energy Preds", "scripts/stage19_graph_energy_meta/16_generate_grouped_oof_energy_predictions.py"),
    ("Step 17: Consolidate Meta Preds", "scripts/stage19_graph_energy_meta/17_generate_grouped_oof_meta_predictions.py"),
    ("Step 18: Build Error Covariance", "scripts/stage19_graph_energy_meta/18_build_error_covariance_model.py"),
    ("Step 19: Build Complementarity Model", "scripts/stage19_graph_energy_meta/19_build_champion_complementarity_model.py"),
    ("Step 20: Train Final Fusion", "scripts/stage19_graph_energy_meta/20_train_final_stage19_fusion.py"),
    ("Step 21: Run Benchmark", "scripts/stage19_graph_energy_meta/21_run_benchmark.py"),
    ("Step 22: Primary Ablation Matrix", "scripts/stage19_graph_energy_meta/22_run_ablation_matrix.py"),
    ("Step 23: Paired Bootstrap", "scripts/stage19_graph_energy_meta/23_run_bootstrap.py"),
    ("Step 24: Zero-Leakage Audit", "scripts/stage19_graph_energy_meta/24_run_leakage_audit.py"),
    ("Step 25: Failure Analysis", "scripts/stage19_graph_energy_meta/25_run_failure_analysis.py"),
    ("Step 26: Counterfactual Attribution", "scripts/stage19_graph_energy_meta/26_run_counterfactual_tests.py"),
    ("Step 27: Energy Consistency Tests", "scripts/stage19_graph_energy_meta/27_run_energy_consistency_tests.py"),
    ("Step 28: Generate Visualizations", "scripts/stage19_graph_energy_meta/28_generate_visualizations.py"),
    ("Step 29: Generate Final Report", "scripts/stage19_graph_energy_meta/29_generate_final_report.py")
]

def main():
    print("=" * 80)
    print("STARTING FULL STAGE 19 MASTER PIPELINE RUNNER (30 STEPS)")
    print("=" * 80)
    t0 = time.time()

    py_exe = sys.executable

    for i, (name, script) in enumerate(STEPS):
        print(f"\n[{i+1}/{len(STEPS)}] Running {name} ({script})...")
        step_t0 = time.time()
        res = subprocess.run([py_exe, script], capture_output=False)
        if res.returncode != 0:
            print(f"\nERROR: {name} failed with exit code {res.returncode}!")
            sys.exit(res.returncode)
        elapsed = time.time() - step_t0
        print(f"COMPLETED: {name} in {elapsed:.1f}s")

    total_time = time.time() - t0
    print("\n" + "=" * 80)
    print(f"STAGE 19 FULL PIPELINE COMPLETED SUCCESSFULLY IN {total_time:.1f}s")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
