"""
Stage 8 Master Pipeline Runner
==============================
Executes Steps 1 through 17 of Stage 8 sequentially:
  - 00_baseline.py
  - 01_flexibility_gate.py
  - 07_static_dynamic_router.py
  - 02_hydration.py
  - 03_counterions.py
  - 04_electrostatics.py
  - 05_dna_groove.py
  - 06_condition_domain.py
  - 08_hydration_cnn.py
  - 09_environment_graph.py
  - 10_physics_residual.py
  - 11_training_engine.py
  - 13_ensemble.py
  - 12_zero_shot.py
  - 14_statistics.py
  - 15_error_analysis.py
  - 16_final_report.py
"""

import sys
import subprocess
import time

import os

STEP_ARTIFACTS = {
    "00_baseline.py": "results/stage8_selective/baseline/stage7_predictions.parquet",
    "01_flexibility_gate.py": "data/unified_2026/stage8/routing/flexibility_gate_scores.parquet",
    "07_static_dynamic_router.py": "data/unified_2026/stage8/routing/routed_dynamic_features_train.npy",
    "02_hydration.py": "data/unified_2026/stage8/hydration/hydration_features.parquet",
    "03_counterions.py": "data/unified_2026/stage8/ions/counterion_features.parquet",
    "04_electrostatics.py": "data/unified_2026/stage8/electrostatics/electrostatic_features.parquet",
    "05_dna_groove.py": "data/unified_2026/stage8/dna_grooves/dna_groove_features.parquet",
    "06_condition_domain.py": "data/unified_2026/stage8/condition/domain_adapted_embeddings_train.npy",
    "08_hydration_cnn.py": "data/unified_2026/stage8/cnn/hydration_cnn_embeddings_train.npy",
    "09_environment_graph.py": "data/unified_2026/stage8/graph/environment_graph_features.parquet",
    "10_physics_residual.py": "data/unified_2026/stage8/embeddings/physics_residual_predictions_oof.npy",
    "11_training_engine.py": "results/stage8_selective/stage8_oof_predictions.parquet",
    "13_ensemble.py": "results/stage8_selective/moe_gating_weights.csv",
    "12_zero_shot.py": "results/stage8_selective/critical_comparison_table.csv",
    "14_statistics.py": "results/stage8_selective/paired_bootstrap_tests.csv",
    "15_error_analysis.py": "results/stage8_selective/error_stratification.csv",
    "16_final_report.py": "results/stage8_selective/STAGE8_GATE.txt"
}

def run_step(script_name, force=False):
    target = STEP_ARTIFACTS.get(script_name)
    if not force and target and os.path.exists(target):
        print(f"\n>>> Skipping {script_name} (Target artifact {target} already exists).")
        return
    cmd = [sys.executable, f"scripts/stage8_selective/{script_name}"]
    print(f"\n>>> Running {script_name}...")
    t0 = time.time()
    res = subprocess.run(cmd, check=True)
    dt = time.time() - t0
    print(f">>> Finished {script_name} in {dt:.1f}s (Exit {res.returncode})")

def main():
    print("=" * 80)
    print("STARTING STAGE 8 AUTOMATED MASTER PIPELINE EXECUTION")
    print("=" * 80)
    total_t0 = time.time()

    steps = [
        "00_baseline.py",
        "01_flexibility_gate.py",
        "07_static_dynamic_router.py",
        "02_hydration.py",
        "03_counterions.py",
        "04_electrostatics.py",
        "05_dna_groove.py",
        "06_condition_domain.py",
        "08_hydration_cnn.py",
        "09_environment_graph.py",
        "10_physics_residual.py",
        "11_training_engine.py",
        "13_ensemble.py",
        "12_zero_shot.py",
        "14_statistics.py",
        "15_error_analysis.py",
        "16_final_report.py"
    ]

    for step in steps:
        run_step(step)

    print("\n" + "=" * 80)
    print(f"ALL STAGE 8 STEPS EXECUTED SUCCESSFULLY in {time.time()-total_t0:.1f}s")
    print("=" * 80)

if __name__ == '__main__':
    main()
