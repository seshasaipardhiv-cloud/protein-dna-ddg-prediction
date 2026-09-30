#!/usr/bin/env python3
"""
Master Pipeline Runner: Stage 61
Executes all 38 pipeline stages of the Physics-Teacher / Experiment-Student architecture:
01: Freeze Governance & Baseline Verification
02: Build Non-Benchmark Complex Registry
03: Homology and Structural Exclusion Audit
04: Generate Massive Synthetic Counterfactuals (N >= 100,000)
05: Run Synthetic Physics Teacher
06: Build & Validate Synthetic Teacher Targets T
07: Train Multi-Task Physics Encoder
08: Masked-Physics Pretraining
09: Contrastive Physics Pretraining Validation
10: Synthetic Counterfactual & Cycle Consistency
11: Build Experimental Student Model
12: Build Structural Environment Conditioning (FiLM)
13: Build Interaction-Change Attention Mechanism
14: Domain Invariance (PDB Adversarial Suppression)
15: Source Invariance (Assay Shortcut Suppression)
16: Cross-Complex Meta-Learning (Leave-One-Complex-Out)
17: Teacher-Student Distillation Audit
18: Train Experimental Calibration Layer
19: Build Multi-Space OOD Detector
20: Train Predictive Uncertainty Model
21: Stage 59 Safety Policy & Expected Utility Gating
22: Nested Candidate Competition (Candidates A-L)
23: Ablation Ladder
24: Pseudo-Blind 500-Split Validation
25: Strict Homology Holdout Validation
26: Synthetic-Teacher Ablation Battery
27: External Synthetic Pretraining Ablation
28: Negative Controls and Placebos (Nulls A-J)
29: Matched Random Policy Oracle (10,000 trials)
30: Explainability Audit
31: Active Coverage & Cap Analysis
32: Freeze Configuration & Cryptographic Lock
33: Sealed Final Benchmark Execution
34: Statistical Significance Testing (10k bootstrap, 20k perm)
35: Unseen Benchmark Complex Breakdown Analysis
36: Zero-Leakage & Governance Integrity Audit
37: Cryptographic Reproducibility Audit
38: Scientific Report Generation
"""

import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_build_nonbenchmark_registry.py",
    "03_build_homology_exclusion.py",
    "04_generate_synthetic_mutations.py",
    "05_run_synthetic_physics_teacher.py",
    "06_build_synthetic_teacher_targets.py",
    "07_train_physics_encoder.py",
    "08_masked_physics_pretraining.py",
    "09_contrastive_physics_pretraining.py",
    "10_cycle_consistency.py",
    "11_build_experimental_student.py",
    "12_build_environment_conditioning.py",
    "13_build_interaction_attention.py",
    "14_domain_invariance.py",
    "15_source_invariance.py",
    "16_meta_learning.py",
    "17_teacher_student_distillation.py",
    "18_train_experimental_calibrator.py",
    "19_build_ood_detector.py",
    "20_train_uncertainty.py",
    "21_stage59_safety_policy.py",
    "22_nested_candidate_competition.py",
    "23_ablation_ladder.py",
    "24_pseudoblind_validation.py",
    "25_homology_holdout.py",
    "26_teacher_ablation.py",
    "27_external_pretrain_ablation.py",
    "28_negative_controls.py",
    "29_random_oracle.py",
    "30_explainability.py",
    "31_active_coverage.py",
    "32_freeze_config.py",
    "33_final_benchmark.py",
    "34_statistics.py",
    "35_complex_analysis.py",
    "36_leakage_audit.py",
    "37_reproducibility.py",
    "38_generate_report.py"
]

def main():
    print("=" * 80)
    print("LAUNCHING STAGE 61 COMPLETE PIPELINE EXECUTION")
    print("=" * 80)
    
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    total_start = time.time()
    
    for idx, script_name in enumerate(SCRIPTS, 1):
        script_path = os.path.join(scripts_dir, script_name)
        assert os.path.exists(script_path), f"Script missing: {script_path}"
        
        print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Executing: {script_name}...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script_path], cwd=os.path.dirname(scripts_dir), capture_output=True, text=True)
        elapsed = time.time() - t0
        
        if res.returncode != 0:
            print(f"FAILED: {script_name} (exit code {res.returncode})")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(1)
        else:
            print(f"COMPLETED in {elapsed:.2f}s")
            lines = [l for l in res.stdout.strip().split("\n") if l.strip()]
            if lines:
                print(f"  Summary: {lines[-1]}")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"STAGE 61 PIPELINE COMPLETED SUCCESSFULLY in {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
