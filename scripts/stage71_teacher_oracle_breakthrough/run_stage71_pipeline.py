"""
Stage 71 - Master Pipeline Runner
Executes the full end-to-end 22-script Teacher-Anchored Oracle Distillation & Residual Error Geometry pipeline.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "01_freeze_governance.py",
    "02_stage70_forensic_audit.py",
    "03_registry.py",
    "04_axis_a_residual_distillation.py",
    "05_axis_b_oracle_advantage_distillation.py",
    "06_axis_c_low_rank_correction_geometry.py",
    "07_axis_d_domain_invariant_correction.py",
    "08_axis_e_test_domain_adaptation.py",
    "09_axis_f_conservative_gating.py",
    "10_axis_g_counterfactual_self_check.py",
    "11_multi_system_combination.py",
    "12_anti_collapse_audit.py",
    "13_complete_complex_holdouts.py",
    "14_random_oracle.py",
    "15_negative_controls.py",
    "16_freeze_config.py",
    "17_final_benchmark.py",
    "18_statistics.py",
    "19_complex_analysis.py",
    "20_leakage_audit.py",
    "21_reproducibility.py",
    "22_generate_report.py"
]

REQUIRED_OUTPUTS = [
    "results/stage71/STAGE71_PREDICTIONS.csv",
    "results/stage71/STAGE71_RESULT.json",
    "results/stage71/STAGE71_RESULT.txt",
    "results/stage71/STAGE71_REPORT.md",
    "results/stage71/STAGE71_EXECUTIVE_SUMMARY.md",
    "results/stage71/STAGE71_FROZEN_CONFIG.json",
    "results/stage71/STAGE71_OOF_PREDICTIONS.csv",
    "results/stage71/STAGE71_RESIDUAL_PREDICTIONS.csv",
    "results/stage71/STAGE71_ORACLE_ADVANTAGE.csv",
    "results/stage71/STAGE71_EXPERT_CORRECTION_MATRIX.csv",
    "results/stage71/STAGE71_LOW_RANK_BASIS.csv",
    "results/stage71/STAGE71_DOMAIN_ADAPTATION.csv",
    "results/stage71/STAGE71_GATE_ANALYSIS.csv",
    "results/stage71/STAGE71_HOLDOUT_RESULTS.csv",
    "results/stage71/STAGE71_BOOTSTRAP_RESULTS.csv",
    "results/stage71/STAGE71_NEGATIVE_CONTROLS.csv",
    "results/stage71/STAGE71_RANDOM_ORACLE.csv",
    "results/stage71/STAGE71_LEAKAGE_AUDIT.json",
    "results/stage71/STAGE71_REPRODUCIBILITY.json",
    "results/stage71/STAGE71_COMPONENT_ABLATION.csv",
    "results/stage71/STAGE71_COMPLEX_ANALYSIS.csv"
]

def main():
    print("================================================================================")
    print("STAGE 71: TEACHER-ANCHORED ORACLE RESIDUAL BREAKTHROUGH PIPELINE")
    print("================================================================================")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    total_start = time.time()
    
    for idx, script in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(script_dir, script)
        if not os.path.exists(script_path):
            print(f"ERROR: Script not found: {script_path}")
            sys.exit(1)
            
        t0 = time.time()
        print(f"\n[{idx:02d}/{len(SCRIPTS):02d}] Running {script}...", flush=True)
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        dur = time.time() - t0
        
        if res.returncode != 0:
            print(f"FAILED: {script} (exited with {res.returncode})")
            print("STDOUT:\n", res.stdout)
            print("STDERR:\n", res.stderr)
            sys.exit(res.returncode)
        else:
            print(res.stdout.strip())
            print(f"SUCCESS: {script} ({dur:.2f}s)")
            
    print("\n================================================================================")
    print("VERIFYING REQUIRED STAGE 71 OUTPUT ARTIFACTS")
    print("================================================================================")
    missing = []
    for out in REQUIRED_OUTPUTS:
        if not os.path.exists(out):
            print(f"  [MISSING] {out}")
            missing.append(out)
        else:
            size_kb = os.path.getsize(out) / 1024.0
            print(f"  [FOUND]   {out:<55} ({size_kb:8.2f} KB)")
            
    if missing:
        print(f"\nFATAL: {len(missing)} required output files are missing!")
        sys.exit(1)
        
    total_dur = time.time() - total_start
    print(f"\nSTAGE 71 PIPELINE COMPLETED SUCCESSFULLY IN {total_dur:.2f}s")
    print("================================================================================")

if __name__ == "__main__":
    main()
