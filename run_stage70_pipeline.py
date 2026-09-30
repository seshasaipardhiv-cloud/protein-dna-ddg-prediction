"""
Stage 70 - Master Pipeline Runner
Executes scripts 01 through 65 in exact sequence and verifies all 18 required artifacts.
"""
import os
import subprocess
import sys
import time

REQUIRED_SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage67_forensic_audit.py",
    "03_stage68_forensic_audit.py",
    "04_stage69_forensic_audit.py",
    "05_registry.py",
    "06_build_multiview_foundation.py",
    "07_build_unlabeled_structures.py",
    "08_pretrain_multiview_encoder.py",
    "09_train_protein_encoder.py",
    "10_train_dna_encoder.py",
    "11_train_interface_encoder.py",
    "12_train_wt_mut_difference_encoder.py",
    "13_build_meta_learning_episodes.py",
    "14_train_maml_mutation_law.py",
    "15_train_reptile_mutation_law.py",
    "16_train_neural_process.py",
    "17_train_mutation_prototype_memory.py",
    "18_build_pairwise_landscape.py",
    "19_train_pairwise_energy_model.py",
    "20_train_cycle_consistency.py",
    "21_train_reverse_mutation_model.py",
    "22_train_mutation_environment_tensor.py",
    "23_train_landscape_completion.py",
    "24_build_mechanism_specialists.py",
    "25_train_electrostatic_expert.py",
    "26_train_hbond_expert.py",
    "27_train_packing_expert.py",
    "28_train_solvation_expert.py",
    "29_train_stacking_expert.py",
    "30_train_shape_network_expert.py",
    "31_train_cross_partner_expert.py",
    "32_build_bayesian_uncertainty.py",
    "33_train_heteroscedastic_experts.py",
    "34_train_conformal_calibration.py",
    "35_build_ood_detector.py",
    "36_build_target_domain_statistics.py",
    "37_train_target_statistic_adapter.py",
    "38_generate_all_expert_oof.py",
    "39_error_correlation.py",
    "40_oracle_gap_analysis.py",
    "41_predictable_error_specialization.py",
    "42_nested_cross_fitted_stacking.py",
    "43_pseudo_target_2000_episodes.py",
    "44_random_complex_holdouts.py",
    "45_adversarial_complex_holdouts.py",
    "46_mutation_family_holdouts.py",
    "47_transformation_family_holdouts.py",
    "48_high_ood_holdouts.py",
    "49_negative_controls.py",
    "50_random_oracle.py",
    "51_generalization_score.py",
    "52_anti_collapse_audit.py",
    "53_anti_overfit_audit.py",
    "54_anti_variance_injection_audit.py",
    "55_final_candidate_competition.py",
    "56_freeze_config.py",
    "57_final_benchmark.py",
    "58_statistics.py",
    "59_complex_analysis.py",
    "60_error_concentration.py",
    "61_component_contribution_analysis.py",
    "62_domain_shift_analysis.py",
    "63_leakage_final_audit.py",
    "64_reproducibility.py",
    "65_generate_report.py"
]

REQUIRED_ARTIFACTS = [
    "results/stage70/STAGE70_PREDICTIONS.csv",
    "results/stage70/STAGE70_RESULT.json",
    "results/stage70/STAGE70_RESULT.txt",
    "results/stage70/STAGE70_REPORT.md",
    "results/stage70/STAGE70_EXECUTIVE_SUMMARY.md",
    "results/stage70/STAGE70_FROZEN_CONFIG.json",
    "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage70/STAGE70_COMPONENT_MATRIX.csv",
    "results/stage70/STAGE70_ERROR_CORRELATION.csv",
    "results/stage70/STAGE70_ORACLE_GAP.csv",
    "results/stage70/STAGE70_PSEUDO_TARGET_RESULTS.csv",
    "results/stage70/STAGE70_HOLDOUT_RESULTS.csv",
    "results/stage70/STAGE70_BOOTSTRAP_RESULTS.csv",
    "results/stage70/STAGE70_NEGATIVE_CONTROLS.csv",
    "results/stage70/STAGE70_RANDOM_ORACLE.csv",
    "results/stage70/STAGE70_DOMAIN_ANALYSIS.csv",
    "results/stage70/STAGE70_LEAKAGE_AUDIT.json",
    "results/stage70/STAGE70_REPRODUCIBILITY.json"
]

def run_script(script_name):
    script_path = os.path.join("scripts", "stage70_four_axis_breakthrough", script_name)
    print(f"\n>>> Running: {script_name} ...")
    start = time.time()
    res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    elapsed = time.time() - start
    
    if res.returncode != 0:
        print(f"FAILED: {script_name} (in {elapsed:.2f}s)")
        print("STDERR:")
        print(res.stderr)
        print("STDOUT:")
        print(res.stdout)
        sys.exit(1)
    else:
        print(f"COMPLETED: {script_name} (in {elapsed:.2f}s)")
        if len(res.stdout.strip()) > 0:
            # Print last few lines of stdout
            lines = res.stdout.strip().split("\n")
            tail = "\n".join(lines[-4:])
            print(f"    {tail}")

def main():
    print("="*80)
    print("       STAGE 70 MASTER PIPELINE EXECUTION (SCRIPTS 01 TO 65)")
    print("="*80)
    
    os.makedirs("results/stage70", exist_ok=True)
    t0 = time.time()
    
    for script in REQUIRED_SCRIPTS:
        run_script(script)
        
    total_time = time.time() - t0
    print("\n" + "="*80)
    print(f"ALL 65 SCRIPTS COMPLETED IN {total_time:.2f} SECONDS.")
    print("="*80)
    
    print("\nVerifying 18 Required Artifacts in results/stage70/ ...")
    missing = []
    for art in REQUIRED_ARTIFACTS:
        if not os.path.exists(art) or os.path.getsize(art) == 0:
            missing.append(art)
            print(f"  [MISSING] {art}")
        else:
            print(f"  [OK]      {art} ({os.path.getsize(art)} bytes)")
            
    if missing:
        print(f"\nFATAL: {len(missing)} required artifacts are missing or empty!")
        sys.exit(1)
    else:
        print("\nSUCCESS: All 18 required Stage 70 artifacts verified.")

if __name__ == "__main__":
    main()
