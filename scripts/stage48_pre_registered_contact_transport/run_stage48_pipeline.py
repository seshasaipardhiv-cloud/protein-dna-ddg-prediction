"""
Stage 48 - Master Pipeline Runner
Executes Steps 01 through 19 strictly in numerical order.
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage48_pre_registered_contact_transport"

STEPS = [
    "01_freeze_stage47_baseline.py",
    "02_build_nested_contact_features.py",
    "03_nested_representation_selection.py",
    "04_nested_model_selection.py",
    "05_nested_beta_calibration.py",
    "06_adaptive_amplitude.py",
    "07_domain_support.py",
    "08_complex_hierarchical_calibration.py",
    "09_orthogonalization.py",
    "10_direction_magnitude.py",
    "11_placebo_distributions.py",
    "12_group_cv.py",
    "13_loco_cv.py",
    "14_freeze_config.py",
    "15_final_benchmark.py",
    "16_statistics.py",
    "17_leakage_audit.py",
    "18_reproducibility.py",
    "19_generate_report.py"
]

def run_pipeline():
    print("=" * 80)
    print("STAGE 48 MASTER PIPELINE RUNNER (19 STEPS)")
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
    print("STAGE 48 COMPLETE PIPELINE EXECUTION FINISHED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()
