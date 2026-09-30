"""
Stage 72 - Master Pipeline Runner
Executes all 24 Stage 72 pipeline scripts sequentially in strict order.
Ensures zero-leakage, cryptographic governance, full validation, and artifact generation.
"""
import os
import subprocess
import sys
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage66_71_forensic_audit.py",
    "03_tail_event_discovery.py",
    "04_tail_sign_model.py",
    "05_tail_magnitude_model.py",
    "06_mutation_operator.py",
    "07_operator_environment_tensor.py",
    "08_hierarchical_residual_field.py",
    "09_invariant_representation.py",
    "10_expert_low_rank_field.py",
    "11_oracle_advantage_distillation.py",
    "12_adaptive_regime_gate.py",
    "13_domain_adaptation.py",
    "14_pseudo_benchmark_batteries.py",
    "15_ablations.py",
    "16_random_oracle.py",
    "17_negative_controls.py",
    "18_freeze_config.py",
    "19_final_benchmark.py",
    "20_statistics.py",
    "21_complex_analysis.py",
    "22_leakage_audit.py",
    "23_reproducibility.py",
    "24_generate_report.py"
]

def main():
    start_time = time.time()
    print("=" * 80)
    print("STARTING STAGE 72 MASTER PIPELINE EXECUTION")
    print("Tail-Event Mutation Law + Hierarchical Residual Field +")
    print("Thermodynamic Operator Factorization + Adaptive Expert Distillation")
    print("=" * 80)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    for i, script_name in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(script_dir, script_name)
        if not os.path.exists(script_path):
            print(f"ERROR: Script not found: {script_path}")
            sys.exit(1)
            
        print(f"\n[{i:02d}/{len(SCRIPTS):02d}] Running {script_name}...")
        t0 = time.time()
        res = subprocess.run([sys.executable, script_path], capture_output=False)
        dt = time.time() - t0
        
        if res.returncode != 0:
            print(f"FAILED: {script_name} returned exit code {res.returncode}")
            sys.exit(res.returncode)
        print(f"Completed {script_name} in {dt:.2f}s")
        
    total_time = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"STAGE 72 PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
