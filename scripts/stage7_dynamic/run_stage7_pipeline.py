"""
Stage 7 Master Pipeline Runner
==============================
Executes Steps 4 through 21 of Stage 7 sequentially:
  - 04_conformation_qc.py
  - 05_dynamic_interface_features.py
  - 06_dynamic_energy_features.py
  - 09_snapshot_encoder.py
  - 12_residual_physics_model.py
  - 13_training_engine.py
  - 16_ensemble.py
  - 15_zero_shot.py
  - 18_error_analysis.py
  - 19_statistics.py
  - 20_final_report.py
"""

import sys
import subprocess
import time

def run_step(script_name):
    cmd = [sys.executable, f"scripts/stage7_dynamic/{script_name}"]
    print(f"\n>>> Running {script_name}...")
    t0 = time.time()
    res = subprocess.run(cmd, check=True)
    dt = time.time() - t0
    print(f">>> Finished {script_name} in {dt:.1f}s (Exit {res.returncode})")

def main():
    print("=" * 80)
    print("STARTING STAGE 7 AUTOMATED PIPELINE EXECUTION (STEPS 4 - 21)")
    print("=" * 80)
    total_t0 = time.time()

    steps = [
        "04_conformation_qc.py",
        "05_dynamic_interface_features.py",
        "06_dynamic_energy_features.py",
        "09_snapshot_encoder.py",
        "12_residual_physics_model.py",
        "13_training_engine.py",
        "16_ensemble.py",
        "15_zero_shot.py",
        "18_error_analysis.py",
        "19_statistics.py",
        "20_final_report.py"
    ]

    for step in steps:
        run_step(step)

    print("\n" + "=" * 80)
    print(f"ALL STAGE 7 STEPS EXECUTED SUCCESSFULLY in {time.time()-total_t0:.1f}s")
    print("=" * 80)

if __name__ == '__main__':
    main()
