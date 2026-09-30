"""
Stage 49 - Master Pipeline Runner
Complex-Conditional Amplitude Meta-Transport
Executes Steps 01 through 19 strictly in numerical order.
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage49_complex_conditional_amplitude"

STEPS = [
    "01_freeze_stage48.py",
    "02_build_complex_meta_targets.py",
    "03_build_target_free_descriptors.py",
    "04_nested_amplitude_estimators.py",
    "05_nested_meta_models.py",
    "06_bounded_amplitude.py",
    "07_shrinkage_model.py",
    "08_mutation_conditioned_beta.py",
    "09_orthogonalized_candidates.py",
    "10_outer_group_cv.py",
    "11_loco.py",
    "12_amplitude_calibration.py",
    "13_negative_controls.py",
    "14_freeze_config.py",
    "15_final_benchmark.py",
    "16_statistics.py",
    "17_leakage_audit.py",
    "18_reproducibility.py",
    "19_generate_report.py"
]

def run_pipeline():
    print("=" * 80)
    print("STAGE 49 MASTER PIPELINE RUNNER (19 STEPS)")
    print("=" * 80)

    for step_file in STEPS:
        script_path = SCRIPTS_DIR / step_file
        print(f"\n>>> Running: {step_file}...")
        cmd = [sys.executable, str(script_path)]
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        if res.returncode != 0:
            print(f"FATAL: Step {step_file} failed with return code {res.returncode}")
            sys.exit(res.returncode)

    print("\n" + "=" * 80)
    print("STAGE 49 COMPLETE PIPELINE EXECUTION FINISHED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()
