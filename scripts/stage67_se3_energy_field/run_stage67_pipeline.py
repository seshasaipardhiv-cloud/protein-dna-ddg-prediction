"""
Stage 67 - Master Pipeline Runner
Executes the full end-to-end 48-script SE(3)-Equivariant Energy Field pipeline.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_registry.py",
    "03_leakage_audit.py",
    "04_build_wt_mut_structural_pairs.py",
    "05_se3_equivariant_encoder.py",
    "06_atom_level_edge_difference.py",
    "07_causal_interaction_graph.py",
    "08_causal_energy_decomposition.py",
    "09_protein_dna_cross_partner_energy.py",
    "10_long_range_spatial_field.py",
    "11_dna_geometry_specialist.py",
    "12_protein_side_specialist.py",
    "13_interface_graph_specialist.py",
    "14_network_propagation_specialist.py",
    "15_structural_complex_latent.py",
    "16_foundation_cross_attention.py",
    "17_case_based_retrieval.py",
    "18_multitask_pretraining.py",
    "19_pairwise_energy_consistency.py",
    "20_cycle_consistency.py",
    "21_train_expert1_se3_atom.py",
    "22_train_expert2_interface_graph.py",
    "23_train_expert3_dna_specialist.py",
    "24_train_expert4_protein_specialist.py",
    "25_train_expert5_cross_tensor_energy.py",
    "26_train_expert6_long_range_field.py",
    "27_train_expert7_network_propagation.py",
    "28_train_expert8_structural_retrieval.py",
    "29_generate_all_expert_oof.py",
    "30_train_expert_advantage_router.py",
    "31_build_nested_cv.py",
    "32_context_ablation_battery.py",
    "33_random_complex_holdouts.py",
    "34_adversarial_holdouts.py",
    "35_mutation_family_holdouts.py",
    "36_transformation_family_holdouts.py",
    "37_negative_controls.py",
    "38_random_oracle.py",
    "39_freeze_config.py",
    "40_final_benchmark.py",
    "41_statistics.py",
    "42_complex_analysis.py",
    "43_error_analysis.py",
    "44_context_analysis.py",
    "45_energy_decomposition_analysis.py",
    "46_leakage_audit.py",
    "47_reproducibility.py",
    "48_generate_report.py"
]

REQUIRED_OUTPUTS = [
    "results/stage67/STAGE67_PREDICTIONS.csv",
    "results/stage67/STAGE67_RESULT.json",
    "results/stage67/STAGE67_RESULT.txt",
    "results/stage67/STAGE67_REPORT.md",
    "results/stage67/STAGE67_EXECUTIVE_SUMMARY.md",
    "results/stage67/STAGE67_FROZEN_CONFIG.json",
    "results/stage67/STAGE67_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage67/STAGE67_ENERGY_COMPONENTS.csv",
    "results/stage67/STAGE67_COMPLEX_ANALYSIS.csv",
    "results/stage67/STAGE67_HOLDOUT_RESULTS.csv",
    "results/stage67/STAGE67_BOOTSTRAP_RESULTS.csv",
    "results/stage67/STAGE67_NEGATIVE_CONTROLS.csv",
    "results/stage67/STAGE67_RANDOM_ORACLE.csv",
    "results/stage67/STAGE67_LEAKAGE_AUDIT.json",
    "results/stage67/STAGE67_REPRODUCIBILITY.json"
]

def main():
    print("================================================================================")
    print("STAGE 67: SE(3)-EQUIVARIANT PAIRED-STATE & ENERGY FIELD PIPELINE")
    print("================================================================================")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    python_exe = sys.executable
    total_start = time.time()

    for idx, script in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(script_dir, script)
        if not os.path.exists(script_path):
            print(f"ERROR: Script not found: {script_path}")
            sys.exit(1)

        t0 = time.time()
        print(f"[{idx:02d}/{len(SCRIPTS):02d}] Running {script}...", flush=True)
        res = subprocess.run([python_exe, script_path], capture_output=True, text=True)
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
