"""
Stage 53 Master Pipeline Runner
Executes Steps 01 through 25 sequentially:
  01_freeze_governance.py
  02_align_data.py
  03_build_mutation_signatures.py
  04_build_chemistry_neighbours.py
  05_build_geometry_neighbours.py
  06_build_mechanism_neighbours.py
  07_build_pca_neighbours.py
  08_build_cross_complex_residuals.py
  09_residual_sign_consensus.py
  10_residual_magnitude_consensus.py
  11_fold_stability.py
  12_trust_gate.py
  13_ood_support.py
  14_trust_region.py
  15_mutation_family_conditioning.py
  16_nested_candidate_competition.py
  17_pseudoblind_validation.py
  18_same_vs_cross_complex.py
  19_negative_controls.py
  20_freeze_config.py
  21_final_benchmark.py
  22_statistics.py
  23_leakage_audit.py
  24_reproducibility.py
  25_generate_report.py
"""

import sys
import time
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage53_counterfactual_residual_manifold"

STEPS = [
    "01_freeze_governance.py",
    "02_align_data.py",
    "03_build_mutation_signatures.py",
    "04_build_chemistry_neighbours.py",
    "05_build_geometry_neighbours.py",
    "06_build_mechanism_neighbours.py",
    "07_build_pca_neighbours.py",
    "08_build_cross_complex_residuals.py",
    "09_residual_sign_consensus.py",
    "10_residual_magnitude_consensus.py",
    "11_fold_stability.py",
    "12_trust_gate.py",
    "13_ood_support.py",
    "14_trust_region.py",
    "15_mutation_family_conditioning.py",
    "16_nested_candidate_competition.py",
    "17_pseudoblind_validation.py",
    "18_same_vs_cross_complex.py",
    "19_negative_controls.py",
    "20_freeze_config.py",
    "21_final_benchmark.py",
    "22_statistics.py",
    "23_leakage_audit.py",
    "24_reproducibility.py",
    "25_generate_report.py",
]


def main():
    print("=" * 80)
    print("STARTING STAGE 53 MASTER PIPELINE EXECUTION")
    print("Stage 53: Cross-Complex Counterfactual Residual Manifold + Trust-Region Transport")
    print(f"Total Steps: {len(STEPS)}")
    print("=" * 80)

    start_time = time.time()

    for idx, script_name in enumerate(STEPS, 1):
        script_path = SCRIPTS_DIR / script_name
        step_str = f"[{idx:02d}/{len(STEPS):02d}] {script_name}"
        print(f"\n>>> EXECUTING: {step_str}")
        step_start = time.time()

        cmd = [sys.executable, str(script_path)]
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))

        elapsed = time.time() - step_start
        if res.returncode != 0:
            print(f"\n[FAILED] {step_str} (Exit code: {res.returncode}, Elapsed: {elapsed:.2f}s)")
            sys.exit(res.returncode)

        print(f"[SUCCESS] {step_str} (Elapsed: {elapsed:.2f}s)")

    total_elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"STAGE 53 PIPELINE COMPLETE! Total Elapsed Time: {total_elapsed:.2f}s ({total_elapsed/60.0:.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    main()
