"""
Stage 46 - Master Pipeline Runner
Orchestrates the entire Stage 46 pipeline: Steps 01 through 14.
"""

import sys
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPT_DIR = PROJECT_ROOT / "scripts" / "stage46_contact_residual_transfer"

STEPS = [
    ("Step 01: Build Contact Representation Datasets", SCRIPT_DIR / "01_build_contact_datasets.py"),
    ("Step 02: Domain Shift Audit", SCRIPT_DIR / "02_domain_shift_audit.py"),
    ("Step 03: Train Contact Residual Specialists (OOF)", SCRIPT_DIR / "03_train_contact_specialist_oof.py"),
    ("Step 04: Residual Orthogonality & Association", SCRIPT_DIR / "04_residual_orthogonality.py"),
    ("Step 05: OOF Beta Surface & Bounds Calibration", SCRIPT_DIR / "05_beta_surface_oof.py"),
    ("Step 06: Feature Decomposition & LOFO Ablation", SCRIPT_DIR / "06_feature_decomposition_ablation.py"),
    ("Step 07: Negative & Placebo Controls", SCRIPT_DIR / "07_run_placebos.py"),
    ("Step 08: 5-Fold PDB GroupKFold Cross-Validation", SCRIPT_DIR / "08_run_group_cv.py"),
    ("Step 09: Leave-One-Complex-Out (LOCO) Cross-Validation", SCRIPT_DIR / "09_run_loco.py"),
    ("Step 10: Single-Pass Benchmark Evaluation", SCRIPT_DIR / "10_run_benchmark.py"),
    ("Step 11: Paired Bootstrap & Statistical Significance", SCRIPT_DIR / "11_run_statistics.py"),
    ("Step 12: Forensic Leakage & Reproducibility Audit", SCRIPT_DIR / "12_audit_leakage.py"),
    ("Step 13: Publication Figures Generation", SCRIPT_DIR / "13_generate_visualizations.py"),
    ("Step 14: Comprehensive Reports & Deliverables", SCRIPT_DIR / "14_generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 46: OFFICIAL PDA CONTACT-FIELD RESIDUAL TRANSFER PIPELINE")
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
    print(f"STAGE 46 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
