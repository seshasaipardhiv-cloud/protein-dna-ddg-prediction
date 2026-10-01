"""
Stage 79 - Pipeline Runner
Executes the full Stage 79 pipeline sequentially:
  00_dataset_inventory.py
  01_master_catalog.py
  02_canonicalize_mutations.py
  03_benchmark_exclusion.py
  04_build_full_training_pool.py
  05_case_census.py
  06_asset_provenance.py
  07_recover_historical_dynamic_assets.py
  08_pool_size_ablation.py
  09_dynamic_state_features.py
  10_dna_dynamic_features.py
  11_hydration_response.py
  12_foundation_transition_features.py
  13_dynamic_mutation_law.py
  14_information_ceiling.py
  15_fold_generalization.py
  16_freeze_config.py
  99_final_benchmark.py
"""
import os
import sys
import subprocess

SCRIPTS = [
    "00_dataset_inventory.py",
    "01_master_catalog.py",
    "02_canonicalize_mutations.py",
    "03_benchmark_exclusion.py",
    "04_build_full_training_pool.py",
    "05_case_census.py",
    "06_asset_provenance.py",
    "07_recover_historical_dynamic_assets.py",
    "08_pool_size_ablation.py",
    "09_dynamic_state_features.py",
    "10_dna_dynamic_features.py",
    "11_hydration_response.py",
    "12_foundation_transition_features.py",
    "13_dynamic_mutation_law.py",
    "14_information_ceiling.py",
    "15_fold_generalization.py",
    "16_freeze_config.py",
    "99_final_benchmark.py"
]

def main():
    print("================================================================")
    print("  RUNNING FULL STAGE 79 SCIENTIFIC PIPELINE")
    print("================================================================")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    for s in SCRIPTS:
        p = os.path.join(script_dir, s)
        print(f"\n>>> Running {s} ...")
        res = subprocess.run([sys.executable, p], cwd=os.path.abspath(os.path.join(script_dir, '..', '..')))
        if res.returncode != 0:
            print(f"FAILED on script {s} with exit code {res.returncode}")
            sys.exit(res.returncode)
            
    print("\n================================================================")
    print("  STAGE 79 PIPELINE COMPLETED SUCCESSFULLY")
    print("================================================================")

if __name__ == "__main__":
    main()
