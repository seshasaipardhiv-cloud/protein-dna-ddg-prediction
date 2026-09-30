"""
Stage 54 Master Pipeline Runner
Executes Steps 01 through 28 sequentially:
  01_freeze_governance.py
  02_align_stage53.py
  03_build_oof_residuals.py
  04_mutation_operator_atlas.py
  05_hierarchical_operator_prior.py
  06_contextual_residual_model.py
  07_sign_probability_model.py
  08_magnitude_model.py
  09_uncertainty_model.py
  10_conformal_calibration.py
  11_doubly_robust_fusion.py
  12_operator_swap_analysis.py
  13_cycle_consistency.py
  14_decision_theoretic_gate.py
  15_trust_region.py
  16_active_fraction_selection.py
  17_nested_candidate_competition.py
  18_selective_risk_curve.py
  19_pseudoblind_validation.py
  20_negative_controls.py
  21_placebo_validation.py
  22_freeze_config.py
  23_final_benchmark.py
  24_statistics.py
  25_complex_level_analysis.py
  26_leakage_audit.py
  27_reproducibility.py
  28_generate_report.py
"""

import sys
import time
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage54_bayes_selective_residual"

STEPS = [
    "01_freeze_governance.py",
    "02_align_stage53.py",
    "03_build_oof_residuals.py",
    "04_mutation_operator_atlas.py",
    "05_hierarchical_operator_prior.py",
    "06_contextual_residual_model.py",
    "07_sign_probability_model.py",
    "08_magnitude_model.py",
    "09_uncertainty_model.py",
    "10_conformal_calibration.py",
    "11_doubly_robust_fusion.py",
    "12_operator_swap_analysis.py",
    "13_cycle_consistency.py",
    "14_decision_theoretic_gate.py",
    "15_trust_region.py",
    "16_active_fraction_selection.py",
    "17_nested_candidate_competition.py",
    "18_selective_risk_curve.py",
    "19_pseudoblind_validation.py",
    "20_negative_controls.py",
    "21_placebo_validation.py",
    "22_freeze_config.py",
    "23_final_benchmark.py",
    "24_statistics.py",
    "25_complex_level_analysis.py",
    "26_leakage_audit.py",
    "27_reproducibility.py",
    "28_generate_report.py",
]


def main():
    print("=" * 80)
    print("STARTING STAGE 54 MASTER PIPELINE EXECUTION")
    print("Stage 54: Bayes-Optimal Selective Residual Field + Conformal Risk Gate")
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
    print(f"STAGE 54 PIPELINE COMPLETE! Total Elapsed Time: {total_elapsed:.2f}s ({total_elapsed/60.0:.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    main()
