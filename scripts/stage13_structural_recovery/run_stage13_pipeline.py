"""
Stage 13 Master Pipeline Runner
===============================
Executes all Stage 13 modular steps in order:
  00. Freeze Stage 10 Champion Registry
  01. Structure Availability & Coverage Audit
  02. Reconstruct WT/MUT Structure Pairs
  03. Reconstruction QC & Geometry Validation
  04. Extract Protein Structural Delta Features
  05. Extract DNA Structural Delta Features
  06. Extract Interface Physical Descriptors
  07. Structural Signal & Feature Quality Audit
  08. Compact Geometric Invariant 3D Model
  09. Separate Structural Experts & Soft Router
  10. Structural Analog Retrieval
  11. Champion Gate & SSE-Optimal Stacking
  12. Primary Ablation Matrix (Models A-L)
  13. Paired Bootstrap & Error Analysis
  14. Final Report & Decision
"""

import os
import sys
import subprocess
import time

SCRIPTS = [
    ("Step 00: Freeze Champion", "scripts/stage13_structural_recovery/00_freeze_stage10_champion.py"),
    ("Step 01: Structure Audit", "scripts/stage13_structural_recovery/01_structure_audit_and_coverage.py"),
    ("Step 02: Reconstruct Pairs", "scripts/stage13_structural_recovery/02_reconstruct_wt_mut_pairs.py"),
    ("Step 03: Reconstruction QC", "scripts/stage13_structural_recovery/03_reconstruction_qc.py"),
    ("Step 04: Protein Features", "scripts/stage13_structural_recovery/04_extract_protein_structural_features.py"),
    ("Step 05: DNA Features", "scripts/stage13_structural_recovery/05_extract_dna_structural_features.py"),
    ("Step 06: Interface Features", "scripts/stage13_structural_recovery/06_extract_interface_physics_features.py"),
    ("Step 07: Signal Audit", "scripts/stage13_structural_recovery/07_structural_signal_audit.py"),
    ("Step 08: Geometric Model", "scripts/stage13_structural_recovery/08_compact_geometric_model.py"),
    ("Step 09: Structural Experts", "scripts/stage13_structural_recovery/09_structural_experts_and_router.py"),
    ("Step 10: Analog Retrieval", "scripts/stage13_structural_recovery/10_structural_analog_retrieval.py"),
    ("Step 11: Champion Gate", "scripts/stage13_structural_recovery/11_champion_gate_and_sse_stacking.py"),
    ("Step 12: Ablation Matrix", "scripts/stage13_structural_recovery/12_ablation_matrix.py"),
    ("Step 13: Bootstrap & Errors", "scripts/stage13_structural_recovery/13_bootstrap_and_error_analysis.py"),
    ("Step 14: Final Report", "scripts/stage13_structural_recovery/14_final_report_and_decision.py"),
]


def main():
    print("=" * 80)
    print("STARTING COMPLETE STAGE 13 PIPELINE")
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
    print(f"STAGE 13 COMPLETE PIPELINE FINISHED SUCCESSFULLY IN {total_dur:.2f}s")
    print("=" * 80)


if __name__ == '__main__':
    main()
