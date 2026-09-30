#!/usr/bin/env python3
"""
Master Pipeline Runner: Stage 60
Executes the complete end-to-end Stage 60 workflow across all 38 pipeline stages:
01: Freeze Governance & Baseline Verification
02: Align Stage 59 OOF Predictions
03: Build WT Interface Graphs
04: Build Mutant Interface Graphs
05: Build Graph Deltas (ΔG = G_MUT - G_WT)
06: Build Thermodynamic Components Factorization
07: Build Interface Attention Mechanism
08: Build Sequence / Mutation Siamese Foundation Encoder
09: Pretrain Multi-Branch Foundation Representation
10: Homology Filter and Exclusion Audit
11: Cross-Complex Contrastive Learning Validation
12: Hard Negative Mining
13: Build Complex Meta-Tasks
14: Cross-Complex Meta-Learning
15: Adversarial Complex-Invariance
16: Adversarial Source-Invariance
17: Train Direct Foundation Predictor (Expert B)
18: Train Thermodynamic Factor Model (Expert C)
19: Train Graph-Edit Model (Expert D)
20: Consolidate 5 Experts & Meta-Model (Expert E)
21: Build Mixture-of-Experts Gating Network
22: Stage 59 Safety Policy & Expected Utility Gating
23: Nested Candidate Competition (Candidates A-L)
24: Ablation Ladder
25: Pseudo-Blind 500-Split Validation
26: 70% Sequence Homology Holdout
27: External Pretraining Control (Model P vs N)
28: Negative Controls and Placebos (Nulls A-J)
29: Matched Random Policy Oracle (10,000 trials)
30: Explainability Audit
31: Active Coverage Grid Analysis
32: Freeze Config & Cryptographic Lock
33: Sealed Final Benchmark Execution
34: Statistical Significance Tests (10k bootstrap, 20k perm)
35: Unseen Complex Breakdown Analysis
36: Zero-Leakage Audit
37: Reproducibility & Cryptographic Hashing
38: Scientific Report Generation
"""

import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_align_stage59_oof.py",
    "03_build_wt_mut_graphs.py",
    "04_build_mutant_graphs.py",
    "05_build_graph_deltas.py",
    "06_build_thermodynamic_components.py",
    "07_build_interface_attention.py",
    "08_build_sequence_mutation_encoder.py",
    "09_pretrain_representation.py",
    "10_homology_filter.py",
    "11_contrastive_pretraining.py",
    "12_hard_negative_mining.py",
    "13_build_complex_meta_tasks.py",
    "14_meta_learning.py",
    "15_complex_invariance.py",
    "16_source_invariance.py",
    "17_train_direct_predictor.py",
    "18_train_thermodynamic_factor_model.py",
    "19_train_graph_model.py",
    "20_train_meta_model.py",
    "21_build_expert_gate.py",
    "22_stage59_safety_policy.py",
    "23_nested_candidate_competition.py",
    "24_ablation_ladder.py",
    "25_pseudoblind_validation.py",
    "26_homology_holdout.py",
    "27_external_pretrain_control.py",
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
    print("LAUNCHING STAGE 60 COMPLETE FOUNDATION MODEL PIPELINE")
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
            # Print brief preview of stdout
            lines = [l for l in res.stdout.strip().split("\n") if l.strip()]
            if lines:
                print(f"  Summary: {lines[-1]}")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"STAGE 60 PIPELINE COMPLETE in {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
