"""
Stage 63 - Master Pipeline Runner
Sequentially executes the complete 38-step Stage 63 pipeline:
Cross-Complex Mutation Landscape Reconstruction + Rank-to-Energy Distillation + Error-Correcting Ensemble.
"""

import os
import sys
import subprocess
import time

def run_step(script_name):
    script_path = os.path.join("scripts/stage63_cross_complex_energy_landscape", script_name)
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
    print("STARTING STAGE 63 PIPELINE EXECUTION")
    print("Cross-Complex Mutation Landscape Reconstruction + Rank-to-Energy Distillation")
    print("================================================================================")
    
    scripts = [
        "01_freeze_governance.py",
        "02_align_stage62_oof.py",
        "03_build_mutation_graph.py",
        "04_build_cross_complex_edges.py",
        "05_build_pairwise_ranking_data.py",
        "06_train_bradley_terry.py",
        "07_train_thurstone.py",
        "08_train_margin_ranker.py",
        "09_build_cycle_constraints.py",
        "10_build_reverse_constraints.py",
        "11_build_residual_ranking_teacher.py",
        "12_build_landscape_coordinates.py",
        "13_graph_diffusion.py",
        "14_build_absolute_calibrator.py",
        "15_build_multiscale_landscape.py",
        "16_domain_robust_ranking.py",
        "17_rank_to_energy_distillation.py",
        "18_build_stage62_residual_landscape.py",
        "19_orthogonalize_signals.py",
        "20_build_landscape_gate.py",
        "21_ood_uncertainty.py",
        "22_nested_candidate_competition.py",
        "23_major_gain_validation.py",
        "24_random_holdout_validation.py",
        "25_adversarial_holdout_validation.py",
        "26_homology_holdout.py",
        "27_calibration_audit.py",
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
    
    start_total = time.time()
    for s in scripts:
        run_step(s)
        
    end_total = time.time()
    print("\n================================================================================")
    print(f"ALL 38 STAGE 63 STEPS COMPLETED SUCCESSFULLY IN {end_total - start_total:.2f}s")
    print("================================================================================")

if __name__ == "__main__":
    main()
