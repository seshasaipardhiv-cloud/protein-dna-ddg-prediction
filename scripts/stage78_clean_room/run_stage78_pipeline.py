"""
Stage 78 Master Pipeline Runner: Clean-Room Physical Information Audit
Executes all Stage 78 steps end-to-end under strict benchmark firewall governance.
"""
import os
import sys
import subprocess
import time

SCRIPTS = [
    "00_benchmark_firewall.py",
    "00_setup_lockbox.py",
    "01_development_dataset.py",
    "02_relaxation_features.py",
    "03_hydration_features.py",
    "04_dna_flexibility.py",
    "05_foundation_delta.py",
    "06_transition_detection.py",
    "07_channel_information_audit.py",
    "08_information_ceiling.py",
    "09_nested_oof_model.py",
    "10_external_holdout.py",
    "11_freeze_config.py",
    "99_final_benchmark.py"
]

def run_script(script_name):
    script_path = os.path.join("scripts", "stage78_clean_room", script_name)
    print(f"\n>>> Running: {script_name} ...")
    start_t = time.time()
    res = subprocess.run([sys.executable, script_path], capture_output=False)
    elapsed = time.time() - start_t
    if res.returncode != 0:
        print(f"FAILED: {script_name} exited with code {res.returncode}")
        sys.exit(res.returncode)
    print(f"COMPLETED: {script_name} in {elapsed:.2f}s")

def main():
    print("=" * 80)
    print("       STAGE 78 CLEAN-ROOM BENCHMARK FIREWALL PIPELINE EXECUTION")
    print("=" * 80)
    total_start = time.time()
    for s in SCRIPTS:
        run_script(s)
    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f"ALL STAGE 78 SCRIPTS COMPLETED SUCCESSFULLY in {total_elapsed:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    main()
