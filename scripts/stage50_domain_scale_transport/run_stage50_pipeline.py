"""
Stage 50 - Master Pipeline Runner
Domain-Scale Residual Transport + Target-Distribution Calibration
Executes Steps 01 through 21 strictly in numerical order.
"""

import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage50_domain_scale_transport"

STEPS = [
    "01_freeze_stage49.py",
    "02_domain_shift_audit.py",
    "03_domain_classifier.py",
    "04_density_ratio.py",
    "05_domain_weighted_contact.py",
    "06_source_aware_transport.py",
    "07_residual_scale_transforms.py",
    "08_quantile_transport.py",
    "09_sign_only_transport.py",
    "10_synthetic_domain_shift.py",
    "11_nested_candidate_competition.py",
    "12_outer_group_cv.py",
    "13_loco.py",
    "14_negative_controls.py",
    "15_amplitude_audit.py",
    "16_freeze_config.py",
    "17_final_benchmark.py",
    "18_statistics.py",
    "19_leakage_audit.py",
    "20_reproducibility.py",
    "21_generate_report.py"
]

def run_pipeline():
    print("=" * 80)
    print("STAGE 50 MASTER PIPELINE RUNNER (21 STEPS)")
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
    print("STAGE 50 COMPLETE PIPELINE EXECUTION FINISHED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    run_pipeline()
