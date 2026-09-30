"""
Stage 10.5: Master Pipeline Runner
==================================
Sequentially executes all 9 audit modules for the Stage 10.5 Experimental Noise Ceiling
and Target Reliability Audit:
  01. 01_target_construction_audit.py
  02. 02_repeated_measurement_audit.py
  03. 03_variability_source_decomposition.py
  04. 04_hierarchical_variance_model.py
  05. 05_heteroscedasticity_audit.py
  06. 06_empirical_bayes_consensus.py
  07. 07_noise_ceiling_bootstrapper.py
  08. 08_anti_bluff_and_decision.py
  09. 09_visual_diagnostics.py
"""

import os
import sys
import time
import subprocess

SCRIPTS = [
    ("Step 1: Target Construction Audit", "scripts/stage10_5_noise_ceiling/01_target_construction_audit.py"),
    ("Step 2: Repeated Measurement Audit", "scripts/stage10_5_noise_ceiling/02_repeated_measurement_audit.py"),
    ("Step 3: Variability Source Decomposition", "scripts/stage10_5_noise_ceiling/03_variability_source_decomposition.py"),
    ("Step 4: Hierarchical Variance Model", "scripts/stage10_5_noise_ceiling/04_hierarchical_variance_model.py"),
    ("Step 5: Heteroscedasticity Audit", "scripts/stage10_5_noise_ceiling/05_heteroscedasticity_audit.py"),
    ("Step 6: Empirical Bayes Consensus Targets", "scripts/stage10_5_noise_ceiling/06_empirical_bayes_consensus.py"),
    ("Step 7: Noise Ceiling & Bootstrap Simulation", "scripts/stage10_5_noise_ceiling/07_noise_ceiling_bootstrapper.py"),
    ("Step 8: Anti-Bluff Audit & Scientific Decision", "scripts/stage10_5_noise_ceiling/08_anti_bluff_and_decision.py"),
    ("Step 9: Visual Publication Diagnostics", "scripts/stage10_5_noise_ceiling/09_visual_diagnostics.py"),
]

def main():
    start_total = time.time()
    print("=" * 80)
    print("STAGE 10.5 — MASTER AUDIT PIPELINE RUNNER")
    print("=" * 80)

    py_exe = sys.executable

    for idx, (title, script_path) in enumerate(SCRIPTS, 1):
        print(f"\n[{idx}/9] RUNNING: {title}")
        print(f"      Script: {script_path}")
        t0 = time.time()
        
        result = subprocess.run([py_exe, script_path], capture_output=True, text=True)
        t_elapsed = time.time() - t0
        
        if result.returncode != 0:
            print(f"FAILED (code {result.returncode}) after {t_elapsed:.2f}s:")
            print(result.stdout)
            print(result.stderr)
            sys.exit(result.returncode)
        else:
            print(f"SUCCESS ({t_elapsed:.2f}s)")
            # Print last few lines of stdout
            lines = [line for line in result.stdout.strip().split('\n') if line]
            for line in lines[-4:]:
                print(f"   | {line}")

    t_total = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"ALL 9 STAGE 10.5 AUDIT MODULES COMPLETED SUCCESSFULLY IN {t_total:.2f}s")
    print("=" * 80)

    # Print final result scorecard
    res_path = "results/stage10_5/STAGE10_5_RESULT.txt"
    if os.path.exists(res_path):
        with open(res_path, 'r', encoding='utf-8') as f:
            print("\n" + f.read())

if __name__ == '__main__':
    main()
