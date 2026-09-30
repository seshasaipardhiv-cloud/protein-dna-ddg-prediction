"""
Stage 73 - Master Pipeline Runner
Executes all 23 Stage 73 pipeline scripts sequentially in strict order.
Ensures zero-leakage, cryptographic governance, full validation, and artifact generation.
"""
import os
import subprocess
import sys
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage66_72_forensic_tail_audit.py",
    "03_conditional_tail_distribution.py",
    "04_multi_quantile_residual_field.py",
    "05_extreme_value_model.py",
    "06_energy_field_interactions.py",
    "07_mutation_operator_manifold.py",
    "08_expert_copula_latent_field.py",
    "09_conformal_selective_transport.py",
    "10_latent_regime_discovery.py",
    "11_tail_recovery_analysis.py",
    "12_assemble_stage73_oof.py",
    "13_pseudo_benchmark_batteries.py",
    "14_ablation_matrix.py",
    "15_random_oracle.py",
    "16_negative_controls.py",
    "17_cryptographic_freeze.py",
    "18_final_benchmark.py",
    "19_statistics.py",
    "20_complex_analysis.py",
    "21_leakage_audit.py",
    "22_reproducibility.py",
    "23_generate_reports.py"
]

def main():
    start_time = time.time()
    print("=" * 80)
    print("STARTING STAGE 73 MASTER PIPELINE EXECUTION")
    print("Extreme-Event Energy Field + Conditional Tail Distribution +")
    print("Expert Copula + Conformal Selective Transport")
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
    print(f"STAGE 73 PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
