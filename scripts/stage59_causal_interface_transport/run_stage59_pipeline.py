"""
Stage 59 — Master Pipeline Runner.
Orchestrates steps 01 through 32 of the Causal Interface-Microenvironment Transport pipeline:
  01_freeze_governance.py
  02_align_stage57_oof.py
  03_build_interface_microenvironments.py
  04_build_wt_mutation_states.py
  05_build_interaction_transformations.py
  06_build_cross_complex_matches.py
  07_build_propensity_model.py
  08_build_outcome_nuisance_model.py
  09_build_difference_in_differences.py
  10_build_doubly_robust_effect.py
  11_build_microenvironment_prototypes.py
  12_build_effect_heterogeneity.py
  13_build_counterfactual_matching.py
  14_build_effect_overlap_gate.py
  15_orthogonalize_against_stage57.py
  16_sign_magnitude_model.py
  17_decision_theoretic_gate.py
  18_nested_candidate_competition.py
  19_pseudoblind_validation.py
  20_microenvironment_placebos.py
  21_random_oracle.py
  22_negative_control_mutations.py
  23_prototype_holdout.py
  24_effect_density_curve.py
  25_active_fraction_selection.py
  26_freeze_config.py
  27_final_benchmark.py
  28_statistics.py
  29_complex_level_analysis.py
  30_leakage_audit.py
  31_reproducibility.py
  32_generate_report.py
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = [
    "01_freeze_governance.py",
    "02_align_stage57_oof.py",
    "03_build_interface_microenvironments.py",
    "04_build_wt_mutation_states.py",
    "05_build_interaction_transformations.py",
    "06_build_cross_complex_matches.py",
    "07_build_propensity_model.py",
    "08_build_outcome_nuisance_model.py",
    "09_build_difference_in_differences.py",
    "10_build_doubly_robust_effect.py",
    "11_build_microenvironment_prototypes.py",
    "12_build_effect_heterogeneity.py",
    "13_build_counterfactual_matching.py",
    "14_build_effect_overlap_gate.py",
    "15_orthogonalize_against_stage57.py",
    "16_sign_magnitude_model.py",
    "17_decision_theoretic_gate.py",
    "18_nested_candidate_competition.py",
    "19_pseudoblind_validation.py",
    "20_microenvironment_placebos.py",
    "21_random_oracle.py",
    "22_negative_control_mutations.py",
    "23_prototype_holdout.py",
    "24_effect_density_curve.py",
    "25_active_fraction_selection.py",
    "26_freeze_config.py",
    "27_final_benchmark.py",
    "28_statistics.py",
    "29_complex_level_analysis.py",
    "30_leakage_audit.py",
    "31_reproducibility.py",
    "32_generate_report.py"
]

script_dir = Path(__file__).parent

print("=" * 80)
print("STAGE 59 — MASTER PIPELINE EXECUTION")
print("Causal Interface-Microenvironment Transport + Difference-in-Differences Field")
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
print(f"STAGE 59 PIPELINE COMPLETED IN {elapsed:.1f}s")
print("=" * 80)
