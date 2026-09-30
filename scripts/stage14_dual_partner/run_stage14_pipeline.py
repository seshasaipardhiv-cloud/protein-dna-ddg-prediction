"""
Stage 14: Literature-Adapted Dual-Partner Master Pipeline Runner
================================================================
Executes all Stage 14 modular pipeline steps in order:
  00. Freeze Stage 13 Champion Registry & Safety Fallback
  01. Extract SAMPDI-3Dv2 Protein Branch Features
  02. Extract 3DNA-DSSR Nucleic Acid Features
  03. Extract PNBACE Energy-Network Graph Features
  04. DeepPNI Relational Atomic GNN & ESM-2 Branch
  05. TopoML Persistent Topology Branch
  06. Evolutionary, FoldX Microenvironment & Condition Features
  07. PNBACE 18-Expert XGBoost Ensemble
  08. Dual-Partner Experts & Learned Soft Router
  09. Differential Evolution Ensemble Optimization
  10. Champion Gate & SSE-Optimal Safety Stacking
  11. Primary Ablation Matrix (Models A-K)
  12. Paired Bootstrap Statistical Validation (2,000 Replicates)
  13. Final Technical Report & Promotion Decision
"""

import os
import sys
import subprocess
import time

SCRIPTS = [
    ("Step 00: Freeze Stage 13 Champion", "scripts/stage14_dual_partner/00_freeze_stage13_champion.py"),
    ("Step 01: SAMPDI-3Dv2 Protein Branch", "scripts/stage14_dual_partner/01_extract_sampdi_protein_features.py"),
    ("Step 02: 3DNA-DSSR DNA Branch", "scripts/stage14_dual_partner/02_extract_dssr_dna_features.py"),
    ("Step 03: PNBACE Energy Network", "scripts/stage14_dual_partner/03_extract_pnbace_energy_network.py"),
    ("Step 04: DeepPNI Relational GNN", "scripts/stage14_dual_partner/04_deeppni_relational_gnn.py"),
    ("Step 05: TopoML Persistent Topology", "scripts/stage14_dual_partner/05_topoml_persistent_topology.py"),
    ("Step 06: Evolutionary & Microenvironment", "scripts/stage14_dual_partner/06_evolutionary_and_microenvironment.py"),
    ("Step 07: 18-Expert XGBoost Ensemble", "scripts/stage14_dual_partner/07_pnbace_expert_ensemble.py"),
    ("Step 08: Dual-Partner Experts & Router", "scripts/stage14_dual_partner/08_dual_partner_experts_and_router.py"),
    ("Step 09: Differential Evolution Optimization", "scripts/stage14_dual_partner/09_differential_evolution_optimization.py"),
    ("Step 10: Champion Gate & Safety Stacking", "scripts/stage14_dual_partner/10_champion_gate_and_safety_stacking.py"),
    ("Step 11: Primary Ablation Matrix (A-K)", "scripts/stage14_dual_partner/11_ablation_matrix.py"),
    ("Step 12: Paired Bootstrap Validation", "scripts/stage14_dual_partner/12_paired_bootstrap_and_validation.py"),
    ("Step 13: Final Report & Decision", "scripts/stage14_dual_partner/13_final_report_and_decision.py"),
]


def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 14: LITERATURE-ADAPTED DUAL-PARTNER PIPELINE")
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
