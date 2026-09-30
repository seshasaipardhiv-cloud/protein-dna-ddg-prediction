"""
Stage 28 REF — Full Pipeline Orchestrator
==========================================
Runs the complete Stage 28 pipeline in sequence:

    00: Verify Stage 26 baseline
    01: Build recognition field features
    02: Train 5-fold CV models
    03: Fit thermodynamic calibration
    04: Generate benchmark predictions
    05: Run official benchmark evaluation
    06: Run statistical tests
    07: Generate visualizations
    08: Generate final report

Usage:
    python scripts/stage28_recognition_field/run_stage28_pipeline.py
    python scripts/stage28_recognition_field/run_stage28_pipeline.py --from-step 3
"""

import os
import sys
import argparse
import subprocess
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '../..'))
PYTHON = os.path.join(PROJECT_ROOT, '.venv', 'Scripts', 'python.exe')

STEPS = [
    ('00', '00_verify_stage26_baseline.py', 'Verify Stage 26 baseline'),
    ('01', '01_build_recognition_features.py', 'Build recognition field features'),
    ('02', '02_train_recognition_field_folds.py', 'Train 5-fold CV models (~5-10 min)'),
    ('03', '03_fit_thermodynamic_calibration.py', 'Fit thermodynamic calibration'),
    ('04', '04_generate_benchmark_predictions.py', 'Generate benchmark predictions'),
    ('05', '05_run_benchmark_evaluation.py', 'Run official benchmark evaluation'),
    ('06', '06_run_statistical_tests.py', 'Run statistical tests'),
    ('07', '07_generate_visualizations.py', 'Generate visualizations'),
    ('08', '08_generate_final_report.py', 'Generate final report'),
]


def run_step(step_id, script_name, description, start_time):
    script_path = os.path.join(SCRIPT_DIR, script_name)
    print(f"\n{'='*80}")
    print(f"STEP {step_id}: {description}")
    print(f"{'='*80}")

    t0 = time.time()
    result = subprocess.run(
        [PYTHON, script_path],
        cwd=PROJECT_ROOT,
        capture_output=False,
    )
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n✗ Step {step_id} FAILED (exit code {result.returncode})")
        return False

    print(f"\n✓ Step {step_id} completed in {elapsed:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser(description='Stage 28 REF Pipeline')
    parser.add_argument('--from-step', type=int, default=0,
                        help='Start from this step number (0-indexed)')
    parser.add_argument('--only-step', type=int, default=None,
                        help='Run only this step number')
    args = parser.parse_args()

    start_time = time.time()
    print("=" * 80)
    print("STAGE 28 REF — RECOGNITION ENERGY FIELD — FULL PIPELINE")
    print("=" * 80)

    steps_to_run = STEPS
    if args.only_step is not None:
        steps_to_run = [STEPS[args.only_step]]
    elif args.from_step > 0:
        steps_to_run = STEPS[args.from_step:]

    print(f"\nSteps to run: {[s[0] for s in steps_to_run]}")

    all_passed = True
    for step_id, script, description in steps_to_run:
        ok = run_step(step_id, script, description, start_time)
        if not ok:
            print(f"\n✗ Pipeline aborted at step {step_id}")
            all_passed = False
            break

    total = time.time() - start_time
    print(f"\n{'='*80}")
    if all_passed:
        print(f"✓ Pipeline COMPLETE in {total:.1f}s")
        print("Results in: results/stage28_ref/")
        print("  - STAGE28_RESULT.txt       : verdict")
        print("  - STAGE28_REF_REPORT.md    : full report")
        print("  - STAGE28_ABLATION_MATRIX.md: ablation table")
        print("  - STAGE28_PREDICTIONS.csv  : per-mutation predictions")
        print("  - figures/                 : 12 diagnostic figures")
    else:
        print("✗ Pipeline FAILED")
    print("=" * 80)


if __name__ == '__main__':
    main()
