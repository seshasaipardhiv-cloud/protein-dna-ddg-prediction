"""
Stage 29 — Master Pipeline Orchestrator
=======================================
Runs the complete Stage 29 pipeline in sequence:
    00: Verify Stage 26 champion baseline
    01: Build interaction patch library (nested radii P2..P10)
    02: Build motif atlases (cross-fold & full-train)
    03: Retrieve analogues & transfer mutation effects
    04: Fit retrieval fusion model on OOF
    05: Run official frozen benchmark evaluation & ablations
    06: Run statistical tests (bootstrap, permutation, complex breakdown)
    07: Generate all 20 diagnostic visualizations
    08: Generate final scientific report

Usage:
    python scripts/stage29_patch_atlas/run_stage29_pipeline.py
    python scripts/stage29_patch_atlas/run_stage29_pipeline.py --from-step 3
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
    ('00', '00_verify_stage26_baseline.py', 'Verify Stage 26 Baseline'),
    ('01', '01_build_patch_library.py', 'Build Interaction Patch Library'),
    ('02', '02_build_motif_atlas.py', 'Build Interaction Motif Atlases'),
    ('03', '03_retrieve_analogues.py', 'Retrieve Analogues & Transfer Effects'),
    ('04', '04_fit_fusion_model.py', 'Fit Retrieval Fusion Model'),
    ('05', '05_run_benchmark_evaluation.py', 'Run Official Benchmark Evaluation'),
    ('06', '06_run_statistics.py', 'Run Statistical Tests & Audits'),
    ('07', '07_generate_visualizations.py', 'Generate 20 Visualizations'),
    ('08', '08_generate_final_report.py', 'Generate Final Scientific Report'),
]


def run_step(step_id, script_name, description):
    script_path = os.path.join(SCRIPT_DIR, script_name)
    print(f"\n{'='*80}")
    print(f"STEP {step_id}: {description}")
    print(f"{'='*80}")

    t0 = time.time()
    result = subprocess.run([PYTHON, script_path], cwd=PROJECT_ROOT, capture_output=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"\n✗ Step {step_id} FAILED with exit code {result.returncode}")
        return False

    print(f"\n✓ Step {step_id} completed successfully in {elapsed:.1f}s")
    return True


def main():
    parser = argparse.ArgumentParser(description='Stage 29 Patch Atlas Pipeline')
    parser.add_argument('--from-step', type=int, default=0, help='Start from this step number (0-8)')
    parser.add_argument('--only-step', type=int, default=None, help='Run only this step number (0-8)')
    args = parser.parse_args()

    start_time = time.time()
    print("=" * 80)
    print("STAGE 29 — PROTEIN-DNA INTERACTION PATCH ATLAS — FULL PIPELINE")
    print("=" * 80)

    steps_to_run = STEPS
    if args.only_step is not None:
        steps_to_run = [STEPS[args.only_step]]
    elif args.from_step > 0:
        steps_to_run = STEPS[args.from_step:]

    print(f"Steps scheduled: {[s[0] for s in steps_to_run]}")

    all_passed = True
    for step_id, script, desc in steps_to_run:
        ok = run_step(step_id, script, desc)
        if not ok:
            all_passed = False
            print(f"\n✗ Pipeline aborted at Step {step_id}")
            break

    total = time.time() - start_time
    print(f"\n{'='*80}")
    if all_passed:
        print(f"✓ STAGE 29 PIPELINE COMPLETE in {total:.1f}s")
        print("Deliverables available in: results/stage29/")
        print("  - STAGE29_RESULT.txt       : Official promotion verdict")
        print("  - STAGE29_REPORT.md        : Comprehensive scientific report")
        print("  - STAGE29_ABLATION_MATRIX.md: Complete ablation & controls table")
        print("  - STAGE29_PREDICTIONS.csv  : Per-mutation predictions & transfer tiers")
        print("  - figures/                 : 20 diagnostic figures")
    else:
        print("✗ STAGE 29 PIPELINE FAILED")
    print("=" * 80)


if __name__ == '__main__':
    main()
