"""
Stage 9 Master Pipeline Runner
==============================
Executes Steps 00 through 16 of Stage 9 sequentially:
  - 00_baseline.py
  - 01_observation_model.py
  - 02_latent_target_builder.py
  - 03_atomic_patch_builder.py
  - 04_hbond_geometry.py
  - 05_water_mediated_network.py
  - 06_atomic_graph.py
  - 07_atomic_cnn.py
  - 08_physical_heads.py
  - 09_condition_model.py
  - 10_selective_router.py
  - 11_training_engine.py
  - 13_ensemble.py
  - 12_zero_shot.py
  - 14_statistics.py
  - 15_error_analysis.py
  - 16_final_report.py
"""

import os
import sys
import subprocess
import time

STEP_ARTIFACTS = {
    "00_baseline.py": "results/stage9_latent_ddg/baseline/stage8_predictions.parquet",
    "01_observation_model.py": "data/unified_2026/stage9/latent_targets/repeated_observation_dataset.parquet",
    "02_latent_target_builder.py": "data/unified_2026/stage9/latent_targets/latent_targets_train.parquet",
    "03_atomic_patch_builder.py": "data/unified_2026/stage9/atomic_patches/atomic_patches_train.npz",
    "04_hbond_geometry.py": "data/unified_2026/stage9/hbond/hbond_geometry_features.parquet",
    "05_water_mediated_network.py": "data/unified_2026/stage9/hydration/water_mediated_network_features.parquet",
    "06_atomic_graph.py": "data/unified_2026/stage9/embeddings/atomic_graph_embeddings_train.npy",
    "07_atomic_cnn.py": "data/unified_2026/stage9/embeddings/atomic_cnn_embeddings_train.npy",
    "08_physical_heads.py": "data/unified_2026/stage9/embeddings/auxiliary_physical_predictions_train.parquet",
    "09_condition_model.py": "data/unified_2026/stage9/embeddings/condition_latent_embeddings_train.npy",
    "10_selective_router.py": "data/unified_2026/stage9/manifests/stage9_routing_states.parquet",
    "11_training_engine.py": "results/stage9_latent_ddg/stage9_oof_predictions.parquet",
    "13_ensemble.py": "results/stage9_latent_ddg/moe_gating_weights.csv",
    "12_zero_shot.py": "results/stage9_latent_ddg/benchmark_comparison_table.csv",
    "14_statistics.py": "results/stage9_latent_ddg/paired_bootstrap_tests.csv",
    "15_error_analysis.py": "results/stage9_latent_ddg/subgroup_error_analysis.csv",
    "16_final_report.py": "results/stage9_latent_ddg/STAGE9_GATE.txt"
}

def run_step(script_name, force=False):
    target = STEP_ARTIFACTS.get(script_name)
    if not force and target and os.path.exists(target):
        print(f"\n>>> Skipping {script_name} (Target artifact {target} already exists).")
        return
    cmd = [sys.executable, f"scripts/stage9_latent_ddg/{script_name}"]
    print(f"\n>>> Running {script_name}...")
    t0 = time.time()
    res = subprocess.run(cmd, check=True)
    dt = time.time() - t0
    print(f">>> Finished {script_name} in {dt:.1f}s (Exit {res.returncode})")

def main():
    print("=" * 80)
    print("STARTING STAGE 9 AUTOMATED MASTER PIPELINE EXECUTION")
    print("=" * 80)
    total_t0 = time.time()

    steps = [
        "00_baseline.py",
        "01_observation_model.py",
        "02_latent_target_builder.py",
        "03_atomic_patch_builder.py",
        "04_hbond_geometry.py",
        "05_water_mediated_network.py",
        "06_atomic_graph.py",
        "07_atomic_cnn.py",
        "08_physical_heads.py",
        "09_condition_model.py",
        "10_selective_router.py",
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
    print(f"ALL STAGE 9 STEPS EXECUTED SUCCESSFULLY in {time.time()-total_t0:.1f}s")
    print("=" * 80)

if __name__ == '__main__':
    main()
