"""
Stage 55 Master Pipeline Runner:
Safe Policy Learning for Residual Interventions + Counterfactual Utility Model
Sequentially executes steps 01 through 28 with automated timing, exit-code checking,
and governance verification.
"""

import sys
import time
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage55_safe_policy_learning"

PIPELINE_STEPS = [
    ("Step 01", "01_freeze_governance.py", "Freeze governance & register Stage 54 baseline"),
    ("Step 02", "02_align_stage54_oof.py", "Align Stage 54 OOF data & compute residuals"),
    ("Step 03", "03_build_counterfactual_utility.py", "Build counterfactual utility matrix"),
    ("Step 04", "04_build_action_grid.py", "Build and evaluate discrete action grids"),
    ("Step 05", "05_build_utility_features.py", "Build target-free utility feature signatures"),
    ("Step 06", "06_train_utility_models.py", "Train and evaluate utility models A through H"),
    ("Step 07", "07_train_improvement_probability.py", "Train improvement probability model P(U > 0)"),
    ("Step 08", "08_train_uncertainty_model.py", "Train action-dependent utility uncertainty model"),
    ("Step 09", "09_conformal_utility.py", "Split-conformal calibration for utility bounds"),
    ("Step 10", "10_monotonic_concave_policy.py", "Enforce and audit monotone concavity"),
    ("Step 11", "11_operator_hierarchy.py", "6-level hierarchical mutation operator prior"),
    ("Step 12", "12_successful_analogue_model.py", "Cross-complex analogue success model"),
    ("Step 13", "13_policy_consensus.py", "Two-policy consensus integration"),
    ("Step 14", "14_policy_stability.py", "Policy stability analysis across CV folds"),
    ("Step 15", "15_action_budget.py", "Learned action budget optimization"),
    ("Step 16", "16_nested_candidate_competition.py", "Nested candidate competition & risk curve"),
    ("Step 17", "17_pseudoblind_validation.py", "Pseudo-blind complete-complex holdouts (N=300)"),
    ("Step 18", "18_negative_controls.py", "Policy negative controls (10 null models, 1000 reps)"),
    ("Step 19", "19_shuffle_placebo.py", "Shuffle placebo anti-overfit test"),
    ("Step 20", "20_uncertainty_stress_test.py", "Uncertainty stress testing"),
    ("Step 21", "21_action_reversal_test.py", "Action reversal directional test"),
    ("Step 22", "22_freeze_config.py", "Freeze configuration & pre-register model"),
    ("Step 23", "23_final_benchmark.py", "Final official benchmark evaluation"),
    ("Step 24", "24_statistics.py", "Statistical bootstrap & permutation significance tests"),
    ("Step 25", "25_complex_level_analysis.py", "Complex-level heterogeneity audit"),
    ("Step 26", "26_leakage_audit.py", "Target and cross-complex leakage audit"),
    ("Step 27", "27_reproducibility.py", "Bit-level reproducibility audit"),
    ("Step 28", "28_generate_report.py", "Generate final comprehensive scientific report")
]


def run_pipeline():
    total_start = time.time()
    print("=" * 80)
    print("STARTING STAGE 55 PIPELINE EXECUTION")
    print("Safe Policy Learning for Residual Interventions + Counterfactual Utility Model")
    print("Permanent Working Baseline: Stage 54 (R^2 = 0.280815, SSE = 1038.5119)")
    print("=" * 80)

    for step_num, script_name, desc in PIPELINE_STEPS:
        step_start = time.time()
        script_path = SCRIPTS_DIR / script_name
        print(f"\n>>> Running {step_num}: {script_name} - {desc}")

        if not script_path.exists():
            print(f"ERROR: Script not found: {script_path}")
            sys.exit(1)

        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(PROJECT_ROOT)
        )

        step_elapsed = time.time() - step_start
        if result.returncode != 0:
            print(f"\nCRITICAL FAILURE: {script_name} failed with returncode {result.returncode}!")
            sys.exit(result.returncode)

        print(f">>> Completed {step_num} in {step_elapsed:.2f}s (Exit code: 0)")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"STAGE 55 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s!")
    print("=" * 80)


if __name__ == "__main__":
    run_pipeline()
