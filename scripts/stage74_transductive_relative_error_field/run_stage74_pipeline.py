"""
Master Pipeline Runner for Stage 74:
TRANSDUCTIVE COMPLEX ERROR FIELD + PAIRWISE MUTATION CONTRASTS + LATENT COMPLEX CALIBRATION + TAIL-SAFE RELATIVE TRANSPORT

Executes scripts 01 through 24 sequentially with strict validation and error handling.
"""
import sys
import subprocess
import time
import os

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage66_73_forensic_audit.py",
    "03_complex_context.py",
    "04_context_encoder.py",
    "05_pair_generation.py",
    "06_pairwise_residual_field.py",
    "07_pairwise_sign_model.py",
    "08_cycle_consistency.py",
    "09_complex_latent_calibration.py",
    "10_relative_absolute_anchor.py",
    "11_complex_tail_distribution.py",
    "12_agreement_transport.py",
    "13_unlabeled_benchmark_context.py",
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
    print("STARTING STAGE 74 TRANSDUCTIVE RELATIVE ERROR FIELD PIPELINE EXECUTION")
    print("=" * 80)
    
    scripts_dir = "scripts/stage74_transductive_relative_error_field"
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
    print(f"STAGE 74 PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {total_time:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
