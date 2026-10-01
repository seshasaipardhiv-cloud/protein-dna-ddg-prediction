"""
Master Pipeline Runner for Stage 75:
MECHANISM-CONDITIONAL MIXTURE OF RESIDUAL LAWS + EXTREME-TAIL SPECIALISTS + COUNTERFACTUAL STATE-DELTA FIELD + OOD ROBUST FUSION

Executes scripts 01 through 24 sequentially with strict validation and error handling.
"""
import sys
import subprocess
import time
import os

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage73_forensic_audit.py",
    "03_mechanism_features.py",
    "04_latent_mechanism_discovery.py",
    "05_mechanism_conditional_models.py",
    "06_tail_specialist_bank.py",
    "07_counterfactual_state_delta.py",
    "08_interaction_energy_field.py",
    "09_expert_latent_signal.py",
    "10_ood_model.py",
    "11_confidence_model.py",
    "12_residual_mixture.py",
    "13_tail_recovery.py",
    "14_pseudo_benchmark_batteries.py",
    "15_ablation_matrix.py",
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
    print("=" * 80)
    print("STARTING STAGE 75 MECHANISM-CONDITIONAL RESIDUAL FIELD PIPELINE EXECUTION")
    print("=" * 80)
    
    scripts_dir = "scripts/stage75_mechanism_conditional_residual_field"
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
    print(f"STAGE 75 PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
