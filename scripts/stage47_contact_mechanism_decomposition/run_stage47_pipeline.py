"""
Stage 47 - Master Pipeline Runner
Orchestrates the entire Stage 47 pipeline: Steps 01 through 14.
"""

import sys
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPT_DIR = PROJECT_ROOT / "scripts" / "stage47_contact_mechanism_decomposition"

STEPS = [
    ("Step 01: Forensic Audit of Stage 46", SCRIPT_DIR / "01_stage46_forensic_audit.py"),
    ("Step 02: Build Contact Channels & Representations", SCRIPT_DIR / "02_build_representations.py"),
    ("Step 03: Contact Mechanism Decomposition (OOF)", SCRIPT_DIR / "03_channel_decomposition_oof.py"),
    ("Step 04: Model Family & Interactions (OOF)", SCRIPT_DIR / "04_model_family_and_interactions_oof.py"),
    ("Step 05: Strict Nested Beta Shrinkage Calibration", SCRIPT_DIR / "05_nested_beta_shrinkage_calibration.py"),
    ("Step 06: Distributionally Robust Training & Gating (OOF)", SCRIPT_DIR / "06_domain_robust_and_gating_oof.py"),
    ("Step 07: Stage 41 Component Orthogonality Audit", SCRIPT_DIR / "07_stage41_orthogonality_oof.py"),
    ("Step 08: Placebo Redesign & Null Distributions (2,000 runs)", SCRIPT_DIR / "08_run_placebos_distribution.py"),
    ("Step 09: 5-Fold GroupKFold & LOCO Cross-Validation", SCRIPT_DIR / "09_run_group_and_loco_cv.py"),
    ("Step 10: Final Single-Pass Benchmark Evaluation", SCRIPT_DIR / "10_run_benchmark_evaluation.py"),
    ("Step 11: Statistical Significance & Bootstrap Analysis", SCRIPT_DIR / "11_run_statistics.py"),
    ("Step 12: Forensic Leakage & Reproducibility Audit", SCRIPT_DIR / "12_audit_leakage.py"),
    ("Step 13: Publication Figures Generation", SCRIPT_DIR / "13_generate_visualizations.py"),
    ("Step 14: Comprehensive Reports & Deliverables", SCRIPT_DIR / "14_generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 47: CONTACT-MECHANISM DECOMPOSITION & ROBUST RESIDUAL TRANSPORT")
    print("=" * 80)

    start_total = time.time()

    for desc, script_path in STEPS:
        print(f"\n>>> Running {desc}...")
        t0 = time.time()
        cmd = [sys.executable, str(script_path)]
        res = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        elapsed = time.time() - t0
        if res.returncode != 0:
            print(f"FAILED: {desc} exited with code {res.returncode}")
            sys.exit(res.returncode)
        print(f">>> Completed {desc} in {elapsed:.2f}s")

    total_elapsed = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 47 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
