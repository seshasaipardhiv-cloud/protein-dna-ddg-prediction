"""
Stage 10 Master Pipeline Runner
================================
Executes Steps 00 through 15 of Stage 10 Residual-Error Breakthrough Engine sequentially:
  - 00_freeze_base_system.py
  - 01_oof_residual_builder.py
  - 02_residual_predictability_audit.py
  - 03_mutation_counterfactual_features.py
  - 04_atomic_residual_graph.py
  - 05_interaction_budget_features.py
  - 06_condition_source_model.py
  - 07_effect_size_specialists.py
  - 08_direction_magnitude_residual.py
  - 09_reliability_and_ood_gate.py
  - 10_calibration_layer.py
  - 11_final_ensemble.py
  - 12_statistics_and_bootstrap.py
  - 13_error_decomposition_and_failures.py
  - 14_visual_diagnostics.py
  - 15_final_report.py
"""

import os
import sys
import subprocess
import time

STEP_ARTIFACTS = {
    "00_freeze_base_system.py": "results/stage10/baseline/stage9_predictions.parquet",
    "01_oof_residual_builder.py": "results/stage10/residual_dataset.parquet",
    "02_residual_predictability_audit.py": "results/stage10/residual_predictability_audit.csv",
    "03_mutation_counterfactual_features.py": "data/stage10/features/mutation_counterfactual_features_train.parquet",
    "04_atomic_residual_graph.py": "data/stage10/features/atomic_residual_graph_embeddings_train.npy",
    "05_interaction_budget_features.py": "data/stage10/features/interaction_budget_features_train.parquet",
    "06_condition_source_model.py": "data/stage10/features/condition_source_residual_features_train.parquet",
    "07_effect_size_specialists.py": "results/stage10/effect_specialist_predictions_oof.parquet",
    "08_direction_magnitude_residual.py": "results/stage10/direction_magnitude_predictions_oof.parquet",
    "09_reliability_and_ood_gate.py": "results/stage10/gate_scores_bench.parquet",
    "10_calibration_layer.py": "results/stage10/calibration_metrics.json",
    "11_final_ensemble.py": "results/stage10/stage10_predictions.parquet",
    "12_statistics_and_bootstrap.py": "results/stage10/stage10_bootstrap.json",
    "13_error_decomposition_and_failures.py": "results/stage10/stage10_error_stratification.csv",
    "14_visual_diagnostics.py": "results/stage10/figures/fig1_observed_vs_predicted_stage10.png",
    "15_final_report.py": "results/stage10/STAGE10_RESULT.txt",
}

def run_step(script_name, force=False):
    target = STEP_ARTIFACTS.get(script_name)
    if not force and target and os.path.exists(target):
        print(f"\n>>> Skipping {script_name} (Target artifact {target} already exists).")
        return
    cmd = [sys.executable, f"scripts/stage10_residual_engine/{script_name}"]
    print(f"\n>>> Running {script_name}...")
    t0 = time.time()
    res = subprocess.run(cmd, check=True)
    dt = time.time() - t0
    print(f">>> Finished {script_name} in {dt:.1f}s (Exit {res.returncode})")

def main():
    print("=" * 80)
    print("STARTING STAGE 10 AUTOMATED MASTER PIPELINE EXECUTION")
    print("=" * 80)
    total_t0 = time.time()

    steps = [
        "00_freeze_base_system.py",
        "01_oof_residual_builder.py",
        "02_residual_predictability_audit.py",
        "03_mutation_counterfactual_features.py",
        "04_atomic_residual_graph.py",
        "05_interaction_budget_features.py",
        "06_condition_source_model.py",
        "07_effect_size_specialists.py",
        "08_direction_magnitude_residual.py",
        "09_reliability_and_ood_gate.py",
        "10_calibration_layer.py",
        "11_final_ensemble.py",
        "12_statistics_and_bootstrap.py",
        "13_error_decomposition_and_failures.py",
        "14_visual_diagnostics.py",
        "15_final_report.py"
    ]

    for step in steps:
        run_step(step)

    print("\n" + "=" * 80)
    print(f"ALL STAGE 10 STEPS EXECUTED SUCCESSFULLY in {time.time()-total_t0:.1f}s")
    print("=" * 80)

if __name__ == '__main__':
    main()
