"""
Stage 45 - Master Pipeline Execution Script
Sequentially executes all 16 steps of the protein-specific PDA residual transport investigation:
  Step 01: build_protein_mask.py
  Step 02: build_oof_pda_predictions.py
  Step 03: build_oof_stage41_residuals.py
  Step 04: residual_orthogonality.py
  Step 05: beta_surface_oof.py
  Step 06: train_reliability.py
  Step 07: train_amplitude.py
  Step 08: run_candidate_models.py
  Step 09: run_placebos.py
  Step 10: run_group_cv.py
  Step 11: run_loco.py
  Step 12: run_benchmark.py
  Step 13: run_statistics.py
  Step 14: audit_leakage.py
  Step 15: generate_visualizations.py
  Step 16: generate_final_report.py
"""

import sys
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage45_protein_pda_transport"

STEPS = [
    ("Step 01: Build Protein Mask", SCRIPTS_DIR / "build_protein_mask.py"),
    ("Step 02: Build OOF PDA Predictions", SCRIPTS_DIR / "build_oof_pda_predictions.py"),
    ("Step 03: Build OOF Stage 41 Residuals", SCRIPTS_DIR / "build_oof_stage41_residuals.py"),
    ("Step 04: Forensic Residual Orthogonality", SCRIPTS_DIR / "residual_orthogonality.py"),
    ("Step 05: Beta Surface & Sign Test (OOF)", SCRIPTS_DIR / "beta_surface_oof.py"),
    ("Step 06: Train Target-Free Reliability", SCRIPTS_DIR / "train_reliability.py"),
    ("Step 07: Train Bounded Amplitude", SCRIPTS_DIR / "train_amplitude.py"),
    ("Step 08: Run Candidate Models (A-E)", SCRIPTS_DIR / "run_candidate_models.py"),
    ("Step 09: Placebo & Negative Controls", SCRIPTS_DIR / "run_placebos.py"),
    ("Step 10: 5-Fold PDB GroupKFold CV", SCRIPTS_DIR / "run_group_cv.py"),
    ("Step 11: Leave-One-Complex-Out (LOCO) CV", SCRIPTS_DIR / "run_loco.py"),
    ("Step 12: Frozen Benchmark Evaluation", SCRIPTS_DIR / "run_benchmark.py"),
    ("Step 13: Statistical Validation", SCRIPTS_DIR / "run_statistics.py"),
    ("Step 14: Forensic Leakage Audit", SCRIPTS_DIR / "audit_leakage.py"),
    ("Step 15: Publication Visualizations (10 Figures)", SCRIPTS_DIR / "generate_visualizations.py"),
    ("Step 16: Compile Final Deliverables", SCRIPTS_DIR / "generate_final_report.py"),
]

def main():
    print("=" * 80)
    print("STARTING STAGE 45 MASTER PIPELINE: PROTEIN-SPECIFIC PDA RESIDUAL TRANSPORT")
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
    print(f"STAGE 45 MASTER PIPELINE FINISHED SUCCESSFULLY IN {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
