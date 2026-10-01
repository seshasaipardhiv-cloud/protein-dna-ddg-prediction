"""
Master Pipeline Runner for Stage 76:
COUNTERFACTUAL MECHANISM GRAPH + EXTREME-TAIL CAUSAL TRANSPORT + META-UNCERTAINTY CALIBRATION + STAGE 75 RESIDUAL BOOST

Executes scripts 01 through 25 sequentially with strict validation and error handling.
"""
import sys
import subprocess
import time
import os

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage75_forensic_audit.py",
    "03_wt_mut_graphs.py",
    "04_graph_delta.py",
    "05_graph_bottleneck.py",
    "06_mechanism_encoder.py",
    "07_extreme_tail_transport.py",
    "08_counterfactual_mechanism.py",
    "09_meta_uncertainty.py",
    "10_ood_invariance.py",
    "11_residual_boost.py",
    "12_interaction_tensor.py",
    "13_contrastive_mechanism_embedding.py",
    "14_tail_weighting.py",
    "15_pseudo_benchmark_batteries.py",
    "16_ablation_matrix.py",
    "17_random_oracle.py",
    "18_negative_controls.py",
    "19_freeze_config.py",
    "20_final_benchmark.py",
    "21_statistics.py",
    "22_complex_analysis.py",
    "23_leakage_audit.py",
    "24_reproducibility.py",
    "25_generate_report.py"
]

def main():
    print("=" * 80)
    print("STARTING STAGE 76 COUNTERFACTUAL MECHANISM GRAPH PIPELINE EXECUTION")
    print("=" * 80)
    
    scripts_dir = "scripts/stage76_counterfactual_mechanism_graph"
    total_start = time.time()
    
    for idx, script in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(scripts_dir, script)
        print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Executing: {script_path} ...")
        t0 = time.time()
        
        result = subprocess.run([sys.executable, script_path], capture_output=False)
        dt = time.time() - t0
        
        if result.returncode != 0:
            print(f"\n[ERROR] Pipeline aborted: {script} failed with return code {result.returncode}")
            sys.exit(result.returncode)
            
        print(f"[{idx:02d}/{len(SCRIPTS):02d}] Completed {script} in {dt:.2f}s")
        
    total_time = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"STAGE 76 PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
