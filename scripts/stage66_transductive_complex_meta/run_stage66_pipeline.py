"""
Stage 66 - Master Pipeline Runner
Executes the full end-to-end 46-script Transductive Complex-Set Meta-Learning pipeline.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_registry.py",
    "03_leakage_audit.py",
    "04_build_multiview_features.py",
    "05_multiview_fusion_encoder.py",
    "06_structural_transformations.py",
    "07_build_complex_mutation_sets.py",
    "08_set_encoder_deepsets.py",
    "09_set_encoder_attention.py",
    "10_set_encoder_hierarchical.py",
    "11_cross_view_contrastive_alignment.py",
    "12_build_complex_graphs.py",
    "13_train_conditional_neural_process.py",
    "14_train_set_conditioned_graph.py",
    "15_train_hierarchical_bayesian.py",
    "16_train_multiview_transformer.py",
    "17_train_mutation_family_graph.py",
    "18_train_protein_specialist.py",
    "19_train_dna_specialist.py",
    "20_train_interface_specialist.py",
    "21_train_analogue_retrieval.py",
    "22_generate_all_expert_oof.py",
    "23_generate_expert_loss_targets.py",
    "24_train_error_predictors.py",
    "25_train_context_aware_router.py",
    "26_train_defer_policy.py",
    "27_build_nested_cv.py",
    "28_context_ablation_experiment.py",
    "29_random_complex_holdouts.py",
    "30_adversarial_holdouts.py",
    "31_leave_transformation_out.py",
    "32_leave_environment_out.py",
    "33_leave_mutation_family_out.py",
    "34_leave_regime_out.py",
    "35_domain_shift_audit.py",
    "36_negative_controls.py",
    "37_random_oracle.py",
    "38_freeze_config.py",
    "39_final_benchmark.py",
    "40_statistics.py",
    "41_complex_analysis.py",
    "42_context_analysis.py",
    "43_error_concentration.py",
    "44_leakage_final_audit.py",
    "45_reproducibility.py",
    "46_generate_report.py"
]

REQUIRED_OUTPUTS = [
    "results/stage66/STAGE66_PREDICTIONS.csv",
    "results/stage66/STAGE66_RESULT.json",
    "results/stage66/STAGE66_RESULT.txt",
    "results/stage66/STAGE66_REPORT.md",
    "results/stage66/STAGE66_EXECUTIVE_SUMMARY.md",
    "results/stage66/STAGE66_FROZEN_CONFIG.json",
    "results/stage66/STAGE66_CONTEXT_EMBEDDINGS.npz",
    "results/stage66/STAGE66_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage66/STAGE66_ROUTER_OOF.csv",
    "results/stage66/STAGE66_CONTEXT_ANALYSIS.csv",
    "results/stage66/STAGE66_HOLDOUT_RESULTS.csv",
    "results/stage66/STAGE66_BOOTSTRAP_RESULTS.csv",
    "results/stage66/STAGE66_NEGATIVE_CONTROLS.csv",
    "results/stage66/STAGE66_RANDOM_ORACLE.csv",
    "results/stage66/STAGE66_LEAKAGE_AUDIT.json"
]

def main():
    print("================================================================================")
    print("STAGE 66: TRANSDUCTIVE COMPLEX-SET META-LEARNING PIPELINE")
    print("================================================================================")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    total_start = time.time()
    
    for idx, script in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(script_dir, script)
        if not os.path.exists(script_path):
            print(f"ERROR: Script not found: {script_path}")
            sys.exit(1)
            
        t0 = time.time()
        print(f"[{idx:02d}/{len(SCRIPTS):02d}] Running {script}...", flush=True)
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        dur = time.time() - t0
        
        if res.returncode != 0:
            print(f"FAILED: {script} (exited with {res.returncode})")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(res.returncode)
        else:
            print(f"      Passed in {dur:.2f}s")
            
    total_dur = time.time() - total_start
    print("================================================================================")
    print(f"ALL {len(SCRIPTS)} SCRIPTS COMPLETED SUCCESSFULLY in {total_dur:.1f}s")
    print("================================================================================")
    
    print("Verifying required artifacts:")
    all_ok = True
    for out in REQUIRED_OUTPUTS:
        if os.path.exists(out) and os.path.getsize(out) > 0:
            print(f"  [OK] {out} ({os.path.getsize(out)} bytes)")
        else:
            print(f"  [MISSING/EMPTY] {out}")
            all_ok = False
            
    if not all_ok:
        print("ERROR: One or more required outputs are missing or empty.")
        sys.exit(1)
    else:
        print("All required outputs are present and verified.")

if __name__ == "__main__":
    main()
