"""
Stage 14 Master Pipeline Runner
===============================
Executes all Stage 14 modular steps in order:
  00. Freeze Stage 13 Champion & Base Manifest
  01. Multi-Scale WT->MUT Thermodynamic Energy Perturbations
  02. Conformer Ensembles & Energy Uncertainty
  03. Evolutionary Cross-Attention Priors & Physical Interactions
  04. Multi-Scale Energy-Structure Consistency Verification
  05. Direct Energy Baselines Signal Audit
  06. Compact Equivariant Geometric Energy Network
  07. Modular Structure-Energy Experts
  08. Direct Energy Calibration & Direction Diagnostic
  09. Source & Assay Protocol Systematic Offsets
  10. Mechanism & Out-of-Distribution Safety Router
  11. Champion Gate & SSE-Optimal Thermodynamic Stacking
  12. Primary Ablation Matrix (Models A-L)
  13. Paired Bootstrap & Stratified Error Analysis
  14. Final Report & Decision
"""

import os
import sys
import subprocess
import time

SCRIPTS = [
    ("Step 00: Freeze Stage 13 Champion", "scripts/stage14_thermodynamic_recovery/00_freeze_stage13_champion.py"),
    ("Step 01: Extract Thermodynamic Perturbations", "scripts/stage14_thermodynamic_recovery/01_extract_thermodynamic_perturbations.py"),
    ("Step 02: Conformer Ensembles & Uncertainty", "scripts/stage14_thermodynamic_recovery/02_conformer_ensemble_and_uncertainty.py"),
    ("Step 03: Evolutionary Priors & Interactions", "scripts/stage14_thermodynamic_recovery/03_evolutionary_priors_and_interactions.py"),
    ("Step 04: Energy-Structure Consistency", "scripts/stage14_thermodynamic_recovery/04_energy_structure_consistency.py"),
    ("Step 05: Direct Energy Baselines Audit", "scripts/stage14_thermodynamic_recovery/05_direct_energy_baselines_audit.py"),
    ("Step 06: Compact Equivariant Energy Model", "scripts/stage14_thermodynamic_recovery/06_compact_equivariant_energy_model.py"),
    ("Step 07: Structure-Energy Experts", "scripts/stage14_thermodynamic_recovery/07_structure_energy_experts.py"),
    ("Step 08: Energy Calibration & Direction", "scripts/stage14_thermodynamic_recovery/08_energy_calibration_and_direction.py"),
    ("Step 09: Source & Assay Correction", "scripts/stage14_thermodynamic_recovery/09_source_assay_correction.py"),
    ("Step 10: Mechanism & OOD Safety Router", "scripts/stage14_thermodynamic_recovery/10_mechanism_and_ood_router.py"),
    ("Step 11: Champion Gate & SSE Stacking", "scripts/stage14_thermodynamic_recovery/11_champion_gate_and_sse_stacking.py"),
    ("Step 12: Primary Ablation Matrix", "scripts/stage14_thermodynamic_recovery/12_primary_ablation_matrix.py"),
    ("Step 13: Paired Bootstrap & Error Analysis", "scripts/stage14_thermodynamic_recovery/13_paired_bootstrap_and_error_analysis.py"),
    ("Step 14: Final Report & Decision", "scripts/stage14_thermodynamic_recovery/14_final_report_and_decision.py"),
]


def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 14 THERMODYNAMIC RECOVERY PIPELINE")
    print("=" * 80)
    start_total = time.time()

    python_exe = sys.executable

    for name, script_path in SCRIPTS:
        print(f"\n>>> Running {name} ({script_path})...")
        t0 = time.time()
        res = subprocess.run([python_exe, script_path], capture_output=True, text=True)
        dur = time.time() - t0

        if res.returncode != 0:
            print(f"FAILED: {name} exited with code {res.returncode}")
            print("STDOUT:\n", res.stdout[-1500:] if len(res.stdout) > 1500 else res.stdout)
            print("STDERR:\n", res.stderr[-1500:] if len(res.stderr) > 1500 else res.stderr)
            sys.exit(res.returncode)
        else:
            print(f"SUCCESS: {name} completed in {dur:.2f}s")

    total_dur = time.time() - start_total
    print("\n" + "=" * 80)
    print(f"STAGE 14 COMPLETE PIPELINE FINISHED SUCCESSFULLY IN {total_dur:.2f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
