"""
Stage 56 Pipeline Runner.
Executes all 27 steps in sequence.
"""
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).parent
STEPS = [
    "01_freeze_governance.py",
    "02_align_stage55_oof.py",
    "03_build_residual_decomposition.py",
    "04_build_complex_centered_residuals.py",
    "05_build_pairwise_mutation_dataset.py",
    "06_build_mutation_operator_graph.py",
    "07_build_cycle_consistency.py",
    "08_build_relative_residual_model.py",
    "09_build_complex_fingerprint.py",
    "10_build_complex_bias_model.py",
    "11_signal_orthogonalization.py",
    "12_relational_trust_gate.py",
    "13_counterfactual_utility_gate.py",
    "14_nested_candidate_competition.py",
    "15_pseudoblind_validation.py",
    "16_negative_controls.py",
    "17_placebo_validation.py",
    "18_reverse_relation_test.py",
    "19_random_oracle_test.py",
    "20_active_fraction_selection.py",
    "21_freeze_config.py",
    # --- BENCHMARK SEAL ---
    "22_final_benchmark.py",
    "23_statistics.py",
    "24_complex_level_analysis.py",
    "25_leakage_audit.py",
    "26_reproducibility.py",
    "27_generate_report.py",
]

def run_step(script_name, cwd):
    script = SCRIPTS_DIR / script_name
    print(f"\n{'='*70}")
    print(f"RUNNING: {script_name}")
    print(f"{'='*70}")
    t0 = time.time()
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=str(cwd),
        capture_output=False,
    )
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n❌ STEP FAILED: {script_name} (exit code {result.returncode})")
        sys.exit(result.returncode)
    print(f"\n✅ DONE: {script_name} ({elapsed:.1f}s)")
    return elapsed

if __name__ == "__main__":
    project_root = Path(__file__).parent.parent.parent
    print("=" * 70)
    print("STAGE 56 — COMPLETE PIPELINE")
    print("=" * 70)
    print(f"Project root : {project_root}")
    print(f"Steps        : {len(STEPS)}")

    total_t0 = time.time()
    for step in STEPS:
        run_step(step, project_root)

    total_elapsed = time.time() - total_t0
    print(f"\n{'='*70}")
    print(f"STAGE 56 PIPELINE COMPLETE ({total_elapsed:.1f}s)")
    print(f"{'='*70}")
    print(f"\nCheck results in: results/stage56/")
    print(f"Final report   : results/stage56/STAGE56_REPORT.md")
    print(f"Final result   : results/stage56/STAGE56_RESULT.json")
