"""
Stage 58 — Master Pipeline Runner.
Orchestrates steps 01 through 29 of the Second-Order Mutation Curvature pipeline:
  01_freeze_governance.py
  02_align_stage57_oof.py
  03_build_second_order_coordinates.py
  04_build_mutation_environment.py
  05_build_cross_complex_triplets.py
  06_fit_low_rank_hessian.py
  07_fit_diagonal_hessian.py
  08_build_environment_conditioned_hessian.py
  09_build_second_difference_field.py
  10_build_quadratic_kernel.py
  11_hessian_symmetry.py
  12_curvature_consensus.py
  13_orthogonalize_against_stage57.py
  14_uncertainty_model.py
  15_decision_theoretic_gate.py
  16_active_fraction_selection.py
  17_nested_candidate_competition.py
  18_pseudoblind_validation.py
  19_hessian_placebos.py
  20_random_oracle.py
  21_hessian_stress_test.py
  22_sign_reversal_test.py
  23_freeze_config.py
  24_final_benchmark.py
  25_statistics.py
  26_complex_level_analysis.py
  27_leakage_audit.py
  28_reproducibility.py
  29_generate_report.py
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    "01_freeze_governance.py",
    "02_align_stage57_oof.py",
    "03_build_second_order_coordinates.py",
    "04_build_mutation_environment.py",
    "05_build_cross_complex_triplets.py",
    "06_fit_low_rank_hessian.py",
    "07_fit_diagonal_hessian.py",
    "08_build_environment_conditioned_hessian.py",
    "09_build_second_difference_field.py",
    "10_build_quadratic_kernel.py",
    "11_hessian_symmetry.py",
    "12_curvature_consensus.py",
    "13_orthogonalize_against_stage57.py",
    "14_uncertainty_model.py",
    "15_decision_theoretic_gate.py",
    "16_active_fraction_selection.py",
    "17_nested_candidate_competition.py",
    "18_pseudoblind_validation.py",
    "19_hessian_placebos.py",
    "20_random_oracle.py",
    "21_hessian_stress_test.py",
    "22_sign_reversal_test.py",
    "23_freeze_config.py",
    "24_final_benchmark.py",
    "25_statistics.py",
    "26_complex_level_analysis.py",
    "27_leakage_audit.py",
    "28_reproducibility.py",
    "29_generate_report.py"
]

script_dir = Path(__file__).parent

print("=" * 80)
print("STAGE 58 — MASTER PIPELINE EXECUTION")
print("Second-Order Mutation Curvature Tensor + Environment-Conditioned Geodesic Transport")
print("=" * 80)

start_all = time.time()

for idx, s in enumerate(SCRIPTS, 1):
    s_path = script_dir / s
    print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Running {s}...")
    t0 = time.time()
    res = subprocess.run([sys.executable, str(s_path)], capture_output=True, text=True)
    dt = time.time() - t0
    
    if res.returncode != 0:
        print(f"FAILED: {s} (exit code {res.returncode}) after {dt:.1f}s")
        print("STDOUT:\n", res.stdout)
        print("STDERR:\n", res.stderr)
        sys.exit(res.returncode)
    else:
        print(f"SUCCESS: {s} completed in {dt:.1f}s")

elapsed = time.time() - start_all
print("\n" + "=" * 80)
print(f"STAGE 58 PIPELINE SUCCESSFULLY COMPLETED IN {elapsed:.1f}s")
print("=" * 80)
