"""
Stage 51 - Master Pipeline Runner
Source-Held-Out Residual Transport + Measurement-Bias Invariance

Executes all 17 steps of the Stage 51 pipeline in sequence.

Usage:
  python run_stage51_pipeline.py

Pipeline steps:
  01 - Freeze governance & baselines
  02 - Build source groups
  03 - Source-held-out splits
  04 - Load & align contact features
  05 - Pre-register candidates
  06 - LOSO transport evaluation
  07 - Negative controls
  08 - Amplitude stability audit
  09 - Candidate selection & stopping decision
  10 - LOCO stability validation
  11 - Group-CV validation
  12 - Freeze configuration
  13 - Final benchmark evaluation (gated)
  14 - Statistical analysis
  15 - Leakage audit
  16 - Reproducibility check
  17 - Generate full report
"""

import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path("A:/project")
sys.path.insert(0, str(PROJECT_ROOT))

SCRIPTS_DIR = PROJECT_ROOT / "scripts" / "stage51_source_heldout_transport"


def run_step(step_name, module_path):
    """Run a pipeline step and return success/failure."""
    print(f"\n{'='*80}")
    print(f"RUNNING: {step_name}")
    print(f"{'='*80}")
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location(step_name, module_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # Call the main function
        main_fn_name = [k for k in dir(mod) if k.startswith("run_")]
        if main_fn_name:
            getattr(mod, main_fn_name[0])()
        print(f"\n[STEP COMPLETED]: {step_name}")
        return True
    except Exception as e:
        print(f"\n[STEP FAILED]: {step_name}")
        print(f"Error: {e}")
        traceback.print_exc()
        return False


steps = [
    ("01_freeze_governance",      SCRIPTS_DIR / "01_freeze_governance.py"),
    ("02_build_source_groups",    SCRIPTS_DIR / "02_build_source_groups.py"),
    ("03_source_heldout_splits",  SCRIPTS_DIR / "03_source_heldout_splits.py"),
    ("04_load_contact_features",  SCRIPTS_DIR / "04_load_contact_features.py"),
    ("05_preregister_candidates", SCRIPTS_DIR / "05_preregister_candidates.py"),
    ("06_loso_transport",         SCRIPTS_DIR / "06_loso_transport_evaluation.py"),
    ("07_negative_controls",      SCRIPTS_DIR / "07_negative_controls.py"),
    ("08_amplitude_audit",        SCRIPTS_DIR / "08_amplitude_stability_audit.py"),
    ("09_candidate_selection",    SCRIPTS_DIR / "09_candidate_selection.py"),
    ("10_loco_validation",        SCRIPTS_DIR / "10_loco_validation.py"),
    ("11_group_cv_validation",    SCRIPTS_DIR / "11_group_cv_validation.py"),
    ("12_freeze_config",          SCRIPTS_DIR / "12_freeze_config.py"),
    ("13_final_benchmark",        SCRIPTS_DIR / "13_final_benchmark.py"),
    ("14_statistics",             SCRIPTS_DIR / "14_statistics.py"),
    ("15_leakage_audit",          SCRIPTS_DIR / "15_leakage_audit.py"),
    ("16_reproducibility",        SCRIPTS_DIR / "16_reproducibility.py"),
    ("17_generate_report",        SCRIPTS_DIR / "17_generate_report.py"),
]

if __name__ == "__main__":
    print("=" * 80)
    print("STAGE 51 — SOURCE-HELD-OUT RESIDUAL TRANSPORT + MEASUREMENT-BIAS INVARIANCE")
    print("Full Pipeline Execution")
    print("=" * 80)

    results = {}
    for step_name, step_path in steps:
        success = run_step(step_name, step_path)
        results[step_name] = "OK" if success else "FAILED"
        if not success:
            print(f"\n[PIPELINE ABORT] Step {step_name} failed. Stopping.")
            break

    print("\n" + "=" * 80)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 80)
    for step_name, status in results.items():
        print(f"  {status:6s}  {step_name}")

    all_ok = all(v == "OK" for v in results.values())
    print(f"\n{'PIPELINE COMPLETE' if all_ok else 'PIPELINE INCOMPLETE'}")
    print("=" * 80)

    if all_ok:
        # Print final verdict
        import json
        result_path = PROJECT_ROOT / "results" / "stage51" / "STAGE51_RESULT.txt"
        if result_path.exists():
            print("\n" + result_path.read_text())
