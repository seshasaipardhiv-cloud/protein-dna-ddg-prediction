"""
Stage 11: Master Pipeline Runner
================================
Sequentially executes all 12 modules for Stage 11: Hybrid Latent-Target + Assay-Harmonized Physics Engine:
  00. 00_freeze_stage10_base.py
  01. 01_build_three_target_views.py
  02. 02_condition_and_source_encoder.py
  03. 03_molecular_physics_features.py
  04. 04_multitask_molecular_model.py
  05. 05_source_heldout_generalization.py
  06. 06_ablation_matrix_and_models.py
  07. 07_secondary_consensus_eval.py
  08. 08_critical_fairness_and_ensemble.py
  09. 09_statistics_and_bootstrap.py
  10. 10_visual_diagnostics.py
  11. 11_final_report_and_decision.py
"""

import os
import sys
import time
import subprocess

SCRIPTS = [
    ("Step 0: Freeze Base System", "scripts/stage11_hybrid_latent/00_freeze_stage10_base.py"),
    ("Step 1: Three Target Views Construction", "scripts/stage11_hybrid_latent/01_build_three_target_views.py"),
    ("Step 2: Condition & Source Calibration", "scripts/stage11_hybrid_latent/02_condition_and_source_encoder.py"),
    ("Step 3: Molecular & Physics Energy Features", "scripts/stage11_hybrid_latent/03_molecular_physics_features.py"),
    ("Step 4: Multi-Task Molecular Model", "scripts/stage11_hybrid_latent/04_multitask_molecular_model.py"),
    ("Step 5: Source/Assay Held-Out Generalization", "scripts/stage11_hybrid_latent/05_source_heldout_generalization.py"),
    ("Step 6: Primary Ablation Matrix (Models A-J)", "scripts/stage11_hybrid_latent/06_ablation_matrix_and_models.py"),
    ("Step 7: Secondary Consensus Evaluation", "scripts/stage11_hybrid_latent/07_secondary_consensus_eval.py"),
    ("Step 8: Critical Fairness & 3-Prediction System", "scripts/stage11_hybrid_latent/08_critical_fairness_and_ensemble.py"),
    ("Step 9: Paired Bootstrap & Error Stratification", "scripts/stage11_hybrid_latent/09_statistics_and_bootstrap.py"),
    ("Step 10: Publication-Grade Visual Diagnostics", "scripts/stage11_hybrid_latent/10_visual_diagnostics.py"),
    ("Step 11: Final Report & Model Decision", "scripts/stage11_hybrid_latent/11_final_report_and_decision.py"),
]

def main():
    start_total = time.time()
    print("=" * 80)
    print("STAGE 11 — MASTER PIPELINE RUNNER")
    print("=" * 80)

    py_exe = sys.executable

    for idx, (title, script_path) in enumerate(SCRIPTS, 0):
        print(f"\n[{idx}/11] RUNNING: {title}")
        print(f"       Script: {script_path}")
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
            lines = [line for line in result.stdout.strip().split('\n') if line]
            for line in lines[-3:]:
                print(f"   | {line}")

    t_total = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"ALL 12 STAGE 11 MODULES COMPLETED SUCCESSFULLY IN {t_total:.2f}s")
    print("=" * 80)

    res_path = "results/stage11/STAGE11_RESULT.txt"
    if os.path.exists(res_path):
        with open(res_path, 'r', encoding='utf-8') as f:
            print("\n" + f.read())

if __name__ == '__main__':
    main()
