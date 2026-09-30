"""
Stage 62 - Master Pipeline Runner
Sequentially executes the complete 38-step Stage 62 pipeline:
Worst-Domain Meta-Learning + Adversarial Pseudo-Benchmark Generation + Residual Expert Transport.
"""

import os
import sys
import subprocess
import time

def run_step(script_name):
    script_path = os.path.join("scripts/stage62_worst_domain_meta_learning", script_name)
    assert os.path.exists(script_path), f"Script not found: {script_path}"
    
    print(f"\n========================================================")
    print(f"RUNNING: {script_name}")
    print(f"========================================================")
    
    t0 = time.time()
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    t1 = time.time()
    
    print(result.stdout)
    if result.returncode != 0:
        print(f"ERROR in {script_name}:\n{result.stderr}")
        sys.exit(1)
        
    print(f"COMPLETED: {script_name} in {t1 - t0:.2f}s")

def main():
    print("================================================================================")
    print("STARTING STAGE 62 PIPELINE EXECUTION")
    print("Worst-Domain Meta-Learning + Adversarial Pseudo-Benchmark + Residual Transport")
    print("================================================================================")
    
    scripts = [
        "01_freeze_governance.py",
        "02_align_stage59_oof.py",
        "03_build_training_domain_registry.py",
        "04_generate_pseudo_domains.py",
        "05_generate_adversarial_domains.py",
        "06_build_domain_features.py",
        "07_build_residual_target.py",
        "08_train_erm_experts.py",
        "09_train_irm_experts.py",
        "10_train_groupdro_experts.py",
        "11_train_cvar_experts.py",
        "12_train_meta_domain_expert.py",
        "13_train_invariant_representation.py",
        "14_domain_factorization.py",
        "15_domain_adversarial_training.py",
        "16_cross_domain_contrastive.py",
        "17_hard_ood_augmentation.py",
        "18_train_expert_gate.py",
        "19_train_uncertainty.py",
        "20_stage59_safety_policy.py",
        "21_adversarial_rounds.py",
        "22_nested_candidate_competition.py",
        "23_ablation_ladder.py",
        "24_random_holdout_validation.py",
        "25_adversarial_holdout_validation.py",
        "26_homology_holdout.py",
        "27_negative_controls.py",
        "28_random_oracle.py",
        "29_worst_domain_analysis.py",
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
    
    start_total = time.time()
    for s in scripts:
        run_step(s)
        
    end_total = time.time()
    print("\n================================================================================")
    print(f"ALL 38 STAGE 62 STEPS COMPLETED SUCCESSFULLY IN {end_total - start_total:.2f}s")
    print("================================================================================")

if __name__ == "__main__":
    main()
