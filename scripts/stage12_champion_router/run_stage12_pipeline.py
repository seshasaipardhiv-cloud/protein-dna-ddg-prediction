"""
Stage 12 - Master Pipeline Runner
===================================
Executes Steps 00 through 11 in automated sequence,
checks return codes, and prints the final scorecard.
"""

import os
import sys
import subprocess
import time

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, '../..'))
_VENV_PY = os.path.join(os.path.dirname(SCRIPTS_DIR), '..', '.venv', 'Scripts', 'python.exe')
PYTHON = os.path.abspath(_VENV_PY) if os.path.exists(os.path.abspath(_VENV_PY)) else sys.executable

STEPS = [
    ("00", "00_freeze_stage10_champion.py",   "Freeze Stage 10 Champion Registry"),
    ("01", "01_expert_feature_engineering.py","Six Expert Feature Banks"),
    ("02", "02_source_invariant_calibration.py", "Source-Invariant Calibration"),
    ("03", "03_six_expert_models.py",          "Six Expert GBM/Ridge Models"),
    ("04", "04_sse_optimal_gate.py",           "SSE-Optimal Expert Gate"),
    ("05", "05_analog_retrieval.py",           "Analog Retrieval Augmentation"),
    ("06", "06_sse_optimal_stacking.py",       "SSE-Optimal Stacking Layer"),
    ("07", "07_champion_gate_safety.py",       "Champion Gate Safety Fallback"),
    ("08", "08_ablation_matrix.py",            "Ablation Matrix (A–K)"),
    ("09", "09_bootstrap_inference.py",        "Paired Bootstrap Inference"),
    ("10", "10_visual_diagnostics.py",         "Visual Diagnostics (8 Figures)"),
    ("11", "11_final_report.py",               "Final Report & Decision"),
]


def run_step(step_num: str, script_name: str, description: str) -> tuple[bool, float]:
    """Run a pipeline step and return (success, elapsed_seconds)."""
    script_path = os.path.join(SCRIPTS_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"  [SKIP] {script_name} not found.")
        return False, 0.0

    start = time.time()
    result = subprocess.run(
        [PYTHON, script_path],
        cwd=PROJECT_ROOT,
        capture_output=False,
        text=True,
    )
    elapsed = time.time() - start
    success = result.returncode == 0
    return success, elapsed


def main():
    print("=" * 80)
    print("STAGE 12 — CHAMPION-PRESERVING DIRECT ΔΔG BREAKTHROUGH ENGINE")
    print("MASTER PIPELINE RUNNER")
    print("=" * 80)
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Python:       {PYTHON}")
    print()

    results = []
    total_start = time.time()

    for step_num, script_name, description in STEPS:
        print(f"\n{'─' * 60}")
        print(f"STEP {step_num}: {description}")
        print(f"{'─' * 60}")
        success, elapsed = run_step(step_num, script_name, description)
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"\n  {status}  (elapsed: {elapsed:.1f}s)")
        results.append((step_num, description, success, elapsed))
        if not success:
            print(f"\n⚠ Step {step_num} FAILED. Aborting pipeline.")
            break

    total_elapsed = time.time() - total_start

    # ── Scorecard ────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("STAGE 12 PIPELINE SCORECARD")
    print("=" * 80)
    print(f"\n{'Step':5s}  {'Description':45s}  {'Status':8s}  {'Time':6s}")
    print("─" * 72)
    for step_num, description, success, elapsed in results:
        status = "PASS" if success else "FAIL"
        print(f"{step_num:5s}  {description:45s}  {status:8s}  {elapsed:5.1f}s")
    print(f"\nTotal elapsed: {total_elapsed:.1f}s")

    n_pass = sum(1 for _, _, ok, _ in results if ok)
    n_total = len(results)
    print(f"\nSteps: {n_pass}/{n_total} passed")

    # Print final result
    result_path = "results/stage12/STAGE12_RESULT.txt"
    if os.path.exists(result_path):
        print("\n" + "=" * 80)
        print("STAGE 12 FINAL RESULT")
        print("=" * 80)
        with open(result_path) as f:
            print(f.read())
    else:
        print("\nSTAGE12_RESULT.txt not found. Pipeline may not have completed.")

    if n_pass == n_total:
        print("\n✓ Stage 12 pipeline completed successfully.")
        return 0
    else:
        print(f"\n✗ Stage 12 pipeline failed at step {results[-1][0]}.")
        return 1


if __name__ == '__main__':
    sys.exit(main())
