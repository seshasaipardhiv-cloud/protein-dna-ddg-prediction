"""
Stage 41 - Master Pipeline Execution Script
Runs all 15 stages of the forensic recovery, zero-shot calibration, statistical validation,
visualization generation, and artifact compilation sequentially.
"""

import sys
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage41_historical_0279"

STEPS = [
    ("Step 01: Scan Historical Runs", SCRIPTS_DIR / "scan_historical_runs.py"),
    ("Step 02: Exact Reconstructions", SCRIPTS_DIR / "reconstruct_historical_candidates.py"),
    ("Step 03: Forensic Leakage Audit", SCRIPTS_DIR / "audit_historical_leakage.py"),
    ("Step 04: Build OOF Candidate Matrices", SCRIPTS_DIR / "build_oof_candidates.py"),
    ("Step 05: Residual & Prediction Correlation", SCRIPTS_DIR / "residual_correlation.py"),
    ("Step 06: Strict OOF Single-Candidate Stacking", SCRIPTS_DIR / "fit_single_candidate_stack.py"),
    ("Step 07: Multi-Candidate Constrained Stacking", SCRIPTS_DIR / "fit_multi_candidate_stack.py"),
    ("Step 08: Component Ablations (A-J)", SCRIPTS_DIR / "run_ablation.py"),
    ("Step 09: Placebo & Negative Controls", SCRIPTS_DIR / "run_placebos.py"),
    ("Step 10: 5-Fold PDB GroupKFold CV", SCRIPTS_DIR / "run_group_cv.py"),
    ("Step 11: Leave-One-Complex-Out (LOCO) CV", SCRIPTS_DIR / "run_loco.py"),
    ("Step 12: Frozen Benchmark Forward Evaluation", SCRIPTS_DIR / "run_benchmark.py"),
    ("Step 13: Statistical Tests (Bootstrap & Permutation)", SCRIPTS_DIR / "run_statistics.py"),
    ("Step 14: Publication Visualizations (16 Figures)", SCRIPTS_DIR / "generate_visualizations.py"),
    ("Step 15: Compile Final Reports & Deliverables", SCRIPTS_DIR / "generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 41 HISTORICAL ~0.279 RECOVERY & RESIDUAL STACKING PIPELINE")
    print("=" * 80)
    start_total = time.time()

    for step_name, script_path in STEPS:
        print(f"\n>>> Running {step_name} [{script_path.name}]...")
        t0 = time.time()
        ret = subprocess.run([sys.executable, str(script_path)], cwd=str(PROJECT_ROOT))
        if ret.returncode != 0:
            print(f"FAILED: {step_name} exited with code {ret.returncode}")
            sys.exit(ret.returncode)
        elapsed = time.time() - t0
        print(f">>> Completed {step_name} in {elapsed:.2f}s")

    total_elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 41 MASTER PIPELINE FINISHED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
