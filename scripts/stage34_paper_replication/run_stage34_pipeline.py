"""
Stage 34 — Master Orchestrator: Literature Feature Bank & Specialist XGBoost
============================================================================
Executes the complete Stage 34 scientific workflow end-to-end:
1. build_training_pool.py
2. audit_sign_convention.py
3. build_reverse_augmented_pool.py
4. extract_pda_features.py
5. extract_mcsm_features.py
6. train_pda_model.py
7. train_mcsm_model.py
8. train_specialists.py
9. train_hybrid.py
10. run_training_size_sweep.py
11. run_group_cv.py
12. run_leave_one_complex_out.py
13. run_benchmark.py
14. run_statistics.py
15. run_leakage_audit.py
16. generate_visualizations.py
17. generate_final_report.py
"""

import os
import sys
import subprocess
import time


def run_step(script_name: str, desc: str):
    print("\n" + "=" * 80)
    print(f"EXECUTING: {desc} ({script_name})")
    print("=" * 80)
    t0 = time.time()
    cmd = [sys.executable, os.path.join("scripts/stage34_paper_replication", script_name)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"ERROR executing {script_name}:")
        print(res.stdout)
        print(res.stderr)
        sys.exit(1)
    print(res.stdout)
    dt = time.time() - t0
    print(f"✓ Completed in {dt:.2f} seconds.\n")


def main():
    print("*" * 80)
    print("STAGE 34: PDA-MUTPRED / mmCSM-NA INSPIRED INTERFACE-PHYSICS FEATURE BANK")
    print("+ REVERSE-MUTATION AUGMENTATION + SPECIALIST XGBOOST")
    print("FULL MASTER EXECUTION PIPELINE")
    print("*" * 80)

    t_start = time.time()

    run_step("build_training_pool.py", "Step 01: Build Comprehensive Non-Benchmark Training Pool")
    run_step("audit_sign_convention.py", "Step 02: Audit Sign Conventions & Units")
    run_step("build_reverse_augmented_pool.py", "Step 03: Build Reverse-Augmented Pools (Fold Isolation)")
    run_step("extract_pda_features.py", "Step 04: Extract PDA-MutPred Feature Bank")
    run_step("extract_mcsm_features.py", "Step 05: Extract mmCSM-NA Graph Signatures & Dynamics")
    run_step("train_pda_model.py", "Step 06: Train & Evaluate PDA-MutPred Model (3-Level CV)")
    run_step("train_mcsm_model.py", "Step 07: Train & Evaluate mmCSM-NA Model")
    run_step("train_specialists.py", "Step 08: Train Protein & DNA Specialists + OOF Gating")
    run_step("train_hybrid.py", "Step 09: Train Hybrid Stacking Ensemble & Orthogonality Test")
    run_step("run_training_size_sweep.py", "Step 10: Training Data Scale Experiment (20 Seeds)")
    run_step("run_group_cv.py", "Step 11: 5-Fold PDB GroupKFold Evaluation")
    run_step("run_leave_one_complex_out.py", "Step 12: Leave-One-Complex-Out (LOCO) CV Diagnostic")
    run_step("run_benchmark.py", "Step 13: Frozen Benchmark Evaluation & 24 Ablations")
    run_step("run_statistics.py", "Step 14: Rigorous Statistics (Bootstrap & Permutation)")
    run_step("run_leakage_audit.py", "Step 15: Zero-Leakage & Information-Flow Audit")
    run_step("generate_visualizations.py", "Step 16: Generate 24 Diagnostic Visualizations")
    run_step("generate_final_report.py", "Step 17: Generate Final Scientific Report & Matrix")

    t_total = time.time() - t_start
    print("*" * 80)
    print(f"STAGE 34 MASTER PIPELINE COMPLETED SUCCESSFULLY IN {t_total:.2f} SECONDS")
    print("*" * 80)


if __name__ == "__main__":
    main()
