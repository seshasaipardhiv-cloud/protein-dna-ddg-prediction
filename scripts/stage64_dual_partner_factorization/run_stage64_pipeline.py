"""
Stage 64 - Master Pipeline Runner
Executes the full end-to-end 41-stage dual-partner factorized interaction pipeline.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_build_full_nonbenchmark_registry.py",
    "03_align_stage62_oof.py",
    "04_split_protein_dna.py",
    "05_build_protein_transformations.py",
    "06_build_dna_transformations.py",
    "07_build_partner_environments.py",
    "08_build_environment_clusters.py",
    "09_build_mutation_operator_matrix.py",
    "10_matrix_factorization.py",
    "11_tensor_factorization.py",
    "12_train_protein_specialist.py",
    "13_train_dna_specialist.py",
    "14_train_joint_interaction_model.py",
    "15_cross_partner_contrastive.py",
    "16_partner_swap_consistency.py",
    "17_build_expert_predictions_oof.py",
    "18_build_expert_advantage_targets.py",
    "19_train_learning_to_defer_router.py",
    "20_train_regret_router.py",
    "21_ood_uncertainty.py",
    "22_stage62_fallback_policy.py",
    "23_nested_candidate_competition.py",
    "24_ablation_ladder.py",
    "25_random_pdb_holdouts.py",
    "26_adversarial_holdouts.py",
    "27_leave_transformation_out.py",
    "28_leave_environment_out.py",
    "29_leave_partner_out.py",
    "30_negative_controls.py",
    "31_random_oracle.py",
    "32_stage62_error_concentration.py",
    "33_explainability.py",
    "34_active_coverage.py",
    "35_freeze_config.py",
    "36_final_benchmark.py",
    "37_statistics.py",
    "38_complex_analysis.py",
    "39_leakage_audit.py",
    "40_reproducibility.py",
    "41_generate_report.py",
]

def main():
    print("======================================================================")
    print("           STARTING STAGE 64 FULL FACTORIZATION PIPELINE              ")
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
            # Print brief stdout snippet
            lines = res.stdout.strip().split('\n')
            for line in lines[-4:]:
                print(f"    {line}")

    elapsed = time.time() - t0
    print("\n======================================================================")
    print(f"       STAGE 64 PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f}s     ")
    print("======================================================================")

if __name__ == "__main__":
    main()
