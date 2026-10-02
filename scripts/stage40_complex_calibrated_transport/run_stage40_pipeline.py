
"""
Stage 40: Master Pipeline Runner
================================
Sequentially executes the complete 15-step Stage 40 experimental protocol:
Step 01: audit_stage36_baseline
Step 02: build_oof_residuals
Step 03: train_sign
Step 04: train_confidence_amplitude
Step 05: train_reliability
Step 06: train_domain_support
Step 07: run_candidate_models
Step 08: run_placebos
Step 09: run_group_cv
Step 10: run_loco
Step 11: run_benchmark
Step 12: run_statistics
Step 13: audit_stage40_leakage

Step 14: generate_visualizations
Step 15: generate_final_report
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.stage40_complex_calibrated_transport.audit_stage36_baseline import run_baseline_audit
from scripts.stage40_complex_calibrated_transport.build_oof_residuals import build_oof_residuals_and_features
from scripts.stage40_complex_calibrated_transport.train_sign import train_direction_models
from scripts.stage40_complex_calibrated_transport.train_confidence_amplitude import train_confidence_amplitude_models
from scripts.stage40_complex_calibrated_transport.train_reliability import train_reliability_and_gates
from scripts.stage40_complex_calibrated_transport.train_domain_support import train_domain_support_models
from scripts.stage40_complex_calibrated_transport.run_candidate_models import run_oof_candidate_evaluations
from scripts.stage40_complex_calibrated_transport.run_placebos import run_placebo_negative_controls
from scripts.stage40_complex_calibrated_transport.run_group_cv import run_group_cv_evaluation
from scripts.stage40_complex_calibrated_transport.run_loco import run_loco_evaluation
from scripts.stage40_complex_calibrated_transport.run_benchmark import run_benchmark_evaluation
from scripts.stage40_complex_calibrated_transport.run_statistics import run_statistical_tests
from scripts.stage40_complex_calibrated_transport.audit_stage40_leakage import run_leakage_audit
from scripts.stage40_complex_calibrated_transport.generate_visualizations import main as run_visualizations
from scripts.stage40_complex_calibrated_transport.generate_final_report import generate_reports


def main():
    t0 = time.time()
    print("=" * 80)
    print("STAGE 40: MASTER PIPELINE EXECUTION")
    print("=" * 80)

    print("\n>>> STEP 01: Audit Frozen Stage 36 Baseline")
    audit_res = run_baseline_audit()
    if audit_res['audit_status'] != 'PASS':
        raise RuntimeError("Baseline audit failed! Halting.")

    print("\n>>> STEP 02: Build OOF Residuals & Feature Matrices")
    build_oof_residuals_and_features()

    print("\n>>> STEP 03: Train Direction & Confidence Models")
    train_direction_models()

    print("\n>>> STEP 04: Train Confidence-to-Amplitude Models")
    train_confidence_amplitude_models()

    print("\n>>> STEP 05: Build Reliability & Gating Modes")
    train_reliability_and_gates()

    print("\n>>> STEP 06: Train Complex-Aware Domain Support")
    train_domain_support_models()

    print("\n>>> STEP 07: Evaluate Candidate Models & Ablations (OOF)")
    run_oof_candidate_evaluations()

    print("\n>>> STEP 08: Run Placebo & Negative Controls")
    run_placebo_negative_controls()

    print("\n>>> STEP 09: Run Nested GroupKFold Cross-Validation")
    run_group_cv_evaluation()

    print("\n>>> STEP 10: Run Leave-One-Complex-Out (LOCO) Evaluation")
    run_loco_evaluation()

    print("\n>>> STEP 11: Run Benchmark Evaluation (Single Untouched Run)")
    run_benchmark_evaluation()

    print("\n>>> STEP 12: Run Rigorous Statistical Tests")
    run_statistical_tests()

    print("\n>>> STEP 13: Strict Zero-Shot Leakage Audit")
    run_leakage_audit()

    print("\n>>> STEP 14: Generate Diagnostic Visualizations")
    run_visualizations()

    print("\n>>> STEP 15: Generate Final Comprehensive Reports")
    generate_reports()

    elapsed = time.time() - t0
    print("\n" + "=" * 80)
    print(f"STAGE 40 PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
