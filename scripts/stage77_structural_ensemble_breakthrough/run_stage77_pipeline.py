"""
Stage 77 - Master Pipeline Runner
Executes all 24 stages of the Stage 77 Structural Ensemble & Physical State-Delta Hybrid Pipeline sequentially:
  01. Cleanup & deprecate obsolete stages (Keep Stage 76 & 73)
  02. Freeze Stage 76 governance baseline
  03. Environment & structural toolchain inventory
  04. Mutant structure & ensemble generation (4-state representation)
  05. Multi-state structural ensemble sampling
  06. Channel A: Structural relaxation delta (DeltaRelax)
  07. Channel B: Interface hydration & solvent reorganization
  08. Channel C: DNA flexibility & conformational response
  09. Channel D: Protein-DNA foundation representations
  10. Structured physical state-delta assembly
  11. Channel independence & information-novelty test
  12. Extreme event structural classifier
  13. Evidence-calibrated unbounded correction
  14. Physical + foundation fusion hybrid model
  15. 14-way architecture ablation matrix
  16. Repeated complete-complex cross-validation battery
  17. Extreme tail battery & error bin decomposition
  18. Cryptographic parameter freeze
  19. Final official benchmark evaluation
  20. Granular tail breakdown
  21. Comprehensive negative controls & falsification battery
  22. Zero-leakage & governance integrity audit
  23. Executive summary & scientific report
  24. Reproducibility & artifact verification
"""
import os
import sys
import time
import subprocess

SCRIPTS = [
    "01_cleanup_stage1_70.py",
    "02_freeze_stage76.py",
    "03_environment_inventory.py",
    "04_mutant_structure_generation.py",
    "05_relaxation_ensemble.py",
    "06_relaxation_features.py",
    "07_hydration_model.py",
    "08_dna_flexibility.py",
    "09_foundation_embeddings.py",
    "10_state_delta_representation.py",
    "11_channel_oof_evaluation.py",
    "12_extreme_event_model.py",
    "13_evidence_calibration.py",
    "14_physical_foundation_fusion.py",
    "15_ablation_matrix.py",
    "16_repeated_complex_holdouts.py",
    "17_extreme_tail_battery.py",
    "18_freeze_config.py",
    "19_final_benchmark.py",
    "20_tail_breakdown.py",
    "21_negative_controls.py",
    "22_leakage_audit.py",
    "23_executive_summary.py",
    "24_reproducibility.py"
]

def main():
    print("=" * 80)
    print("       STAGE 77: STRUCTURAL ENSEMBLE BREAKTHROUGH PIPELINE RUNNER")
    print("=" * 80)
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    start_time = time.time()
    
    for i, script_name in enumerate(SCRIPTS, start=1):
        script_path = os.path.join(script_dir, script_name)
        print(f"\n[{i:02d}/24] Launching {script_name}...")
        step_start = time.time()
        
        res = subprocess.run([sys.executable, script_path], cwd=os.getcwd())
        step_elapsed = time.time() - step_start
        
        if res.returncode != 0:
            print(f"\n[ERROR] Step {i:02d} ({script_name}) failed with exit code {res.returncode}!")
            sys.exit(res.returncode)
            
        print(f"[{i:02d}/24] Completed {script_name} in {step_elapsed:.1f}s.")
        
    total_elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"  STAGE 77 PIPELINE COMPLETED SUCCESSFULLY IN {total_elapsed:.1f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
