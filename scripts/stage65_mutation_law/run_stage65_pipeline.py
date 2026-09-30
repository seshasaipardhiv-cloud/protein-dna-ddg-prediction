"""
Stage 65 - Master Pipeline Runner
Executes the full end-to-end 46-script Zero-Shot Mutation-Law Reconstruction Engine pipeline.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_registry.py",
    "03_leakage_audit.py",
    "04_build_mutation_operator_space.py",
    "05_build_protein_environment.py",
    "06_build_dna_environment.py",
    "07_build_interface_transformations.py",
    "08_build_complex_latents.py",
    "09_build_mutation_family_graph.py",
    "10_pretrain_mutation_encoder.py",
    "11_pretrain_environment_encoder.py",
    "12_discover_interaction_regimes.py",
    "13_train_mutation_law_model.py",
    "14_train_graph_transform_model.py",
    "15_train_protein_specialist.py",
    "16_train_dna_specialist.py",
    "17_train_interface_specialist.py",
    "18_train_energy_decomposition.py",
    "19_train_analogue_retrieval.py",
    "20_generate_all_expert_oof.py",
    "21_generate_expert_loss_targets.py",
    "22_train_error_predictors.py",
    "23_train_generalization_router.py",
    "24_train_defer_policy.py",
    "25_build_nested_cv.py",
    "26_random_complex_holdouts.py",
    "27_adversarial_holdouts.py",
    "28_leave_transformation_out.py",
    "29_leave_environment_out.py",
    "30_leave_partner_out.py",
    "31_leave_mutation_family_out.py",
    "32_leave_regime_out.py",
    "33_domain_shift_audit.py",
    "34_negative_controls.py",
    "35_random_oracle.py",
    "36_robust_objective.py",
    "37_candidate_competition.py",
    "38_final_freeze.py",
    "39_final_benchmark.py",
    "40_statistics.py",
    "41_complex_analysis.py",
    "42_error_concentration.py",
    "43_explainability.py",
    "44_leakage_final_audit.py",
    "45_reproducibility.py",
    "46_generate_report.py"
]

REQUIRED_OUTPUTS = [
    "results/stage65/STAGE65_PREDICTIONS.csv",
    "results/stage65/STAGE65_RESULT.json",
    "results/stage65/STAGE65_RESULT.txt",
    "results/stage65/STAGE65_REPORT.md",
    "results/stage65/STAGE65_EXECUTIVE_SUMMARY.md",
    "results/stage65/STAGE65_FROZEN_CONFIG.json",
    "results/stage65/STAGE65_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage65/STAGE65_ROUTER_OOF.csv",
    "results/stage65/STAGE65_COMPLEX_RESULTS.csv",
    "results/stage65/STAGE65_BOOTSTRAP_RESULTS.csv",
    "results/stage65/STAGE65_NEGATIVE_CONTROLS.csv",
    "results/stage65/STAGE65_RANDOM_ORACLE.csv",
    "results/stage65/STAGE65_LEAKAGE_AUDIT.json"
]

def main():
    print("======================================================================")
    print("       STARTING STAGE 65 ZERO-SHOT MUTATION-LAW PIPELINE               ")
    print("======================================================================")
    t0 = time.time()
    script_dir = os.path.dirname(os.path.abspath(__file__))

    for idx, script in enumerate(SCRIPTS, 1):
        script_path = os.path.join(script_dir, script)
        print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Executing {script}...")
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)

        if res.returncode != 0:
            print(f"FAILED: {script}")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(1)
        else:
            lines = res.stdout.strip().split('\n')
            for line in lines[-3:]:
                print(f"    {line}")

    # Verify all required output files exist
    print("\nVerifying required outputs...")
    for out_file in REQUIRED_OUTPUTS:
        assert os.path.exists(out_file), f"Missing required output file: {out_file}"
        print(f"  [OK] {out_file}")

    elapsed = time.time() - t0
    print("\n======================================================================")
    print(f"   STAGE 65 PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f}s          ")
    print("======================================================================")

if __name__ == "__main__":
    main()
