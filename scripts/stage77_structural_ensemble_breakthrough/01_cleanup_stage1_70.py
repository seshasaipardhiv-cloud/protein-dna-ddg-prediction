"""
Stage 77 - Script 01: Repository Cleanup & Governance Manifest Generation
Safely removes obsolete experimental stages (Stages 1 through 70) while strictly
preserving all shared infrastructure, raw datasets, PDB structures, benchmark definitions,
frozen labels, and Stage 71-76 reproducible baselines.
Outputs:
  results/stage77/STAGE77_CLEANUP_MANIFEST.json
"""
import os
import shutil
import glob
import re
import json

CRITICAL_PRESERVED_FILES = [
    "results/stage42/pda_features_bench.parquet",
    "results/stage60/stage60_mutant_graph_features.npz",
    "results/stage60/stage60_wt_graph_features.npz",
    "results/stage66/STAGE66_PREDICTIONS.csv",
    "results/stage70/stage70_aligned_dev.parquet",
    "results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv",
    "results/stage70/stage70_expert_predictions_bench.csv"
]

def main():
    print("=== Stage 77 - Step 01: Repository Cleanup (Stages 1 through 70) ===")
    os.makedirs("results/stage77", exist_ok=True)
    os.makedirs("data/shared_stage_assets", exist_ok=True)
    
    deleted_paths = []
    preserved_records = []
    
    # 1. First, copy critical files to clean common shared directory
    print("\n  1. Preserving Critical Shared Assets in data/shared_stage_assets/ ...")
    for cp in CRITICAL_PRESERVED_FILES:
        if os.path.exists(cp):
            dest = os.path.join("data/shared_stage_assets", os.path.basename(cp))
            shutil.copy2(cp, dest)
            print(f"     Preserved -> {dest}")
            preserved_records.append({
                "original_path": cp,
                "shared_backup_path": dest,
                "reason": "Required as frozen benchmark/development feature definition for Stages 71-77",
                "used_by": ["Stage71", "Stage72", "Stage73", "Stage74", "Stage75", "Stage76", "Stage77"]
            })
        else:
            print(f"     [WARNING] Critical file not found: {cp}")
            
    # Also record raw data preservation
    preserved_records.append({
        "path": "data/raw/pdb",
        "reason": "Source PDB crystal structures for all protein-DNA complexes",
        "used_by": ["All stages"]
    })
    preserved_records.append({
        "path": "data/raw/reference",
        "reason": "Biophysical reference tables (aa_20vdrch, rotabase, potential_res)",
        "used_by": ["All stages"]
    })
    
    # 2. Cleanup Obsolete Scripts (scripts/stage1_* to scripts/stage70_*)
    print("\n  2. Removing Obsolete Script Directories (Stages 1 through 70) ...")
    script_stage_dirs = glob.glob("scripts/stage*")
    deleted_script_count = 0
    for sd in script_stage_dirs:
        m = re.search(r'stage([0-9]+)', sd)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 70:
                shutil.rmtree(sd, ignore_errors=True)
                deleted_paths.append(sd.replace("\\", "/"))
                deleted_script_count += 1
    print(f"     Removed {deleted_script_count} obsolete script directories.")
    
    # 3. Cleanup Obsolete Results (results/stage1 to results/stage70, keeping critical files)
    print("\n  3. Cleaning Obsolete Result Directories ...")
    result_stage_dirs = glob.glob("results/stage*")
    deleted_results_count = 0
    for rd in result_stage_dirs:
        m = re.search(r'stage([0-9]+)', rd)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 70:
                # Check if this directory contains any critical file
                files_in_rd = [os.path.join(rd, f).replace("\\", "/") for f in os.listdir(rd)] if os.path.exists(rd) else []
                has_critical = any(cf in files_in_rd for cf in CRITICAL_PRESERVED_FILES)
                
                if has_critical:
                    # Only delete non-critical files
                    for f in os.listdir(rd):
                        fp = os.path.join(rd, f).replace("\\", "/")
                        if fp not in CRITICAL_PRESERVED_FILES:
                            if os.path.isdir(fp):
                                shutil.rmtree(fp, ignore_errors=True)
                            else:
                                os.remove(fp)
                            deleted_paths.append(fp)
                    print(f"     Pruned obsolete outputs in {rd} (preserved critical features).")
                else:
                    shutil.rmtree(rd, ignore_errors=True)
                    deleted_paths.append(rd.replace("\\", "/"))
                    deleted_results_count += 1
    print(f"     Removed {deleted_results_count} entirely obsolete result directories.")
    
    # 4. Cleanup Obsolete Data stage directories (data/stage10 to data/stage44)
    print("\n  4. Removing Obsolete Data Cache Directories ...")
    data_stage_dirs = glob.glob("data/stage*")
    deleted_data_count = 0
    for dd in data_stage_dirs:
        m = re.search(r'stage([0-9]+)', dd)
        if m:
            num = int(m.group(1))
            if 1 <= num <= 70:
                shutil.rmtree(dd, ignore_errors=True)
                deleted_paths.append(dd.replace("\\", "/"))
                deleted_data_count += 1
    print(f"     Removed {deleted_data_count} obsolete data cache directories.")
    
    # 5. Cleanup Obsolete Reports, Figures, Models
    print("\n  5. Removing Obsolete Reports, Figures, and Models ...")
    for parent in ["reports", "figures", "models"]:
        subdirs = glob.glob(f"{parent}/stage*")
        for sub in subdirs:
            m = re.search(r'stage([0-9]+)', sub)
            if m:
                num = int(m.group(1))
                if 1 <= num <= 70:
                    shutil.rmtree(sub, ignore_errors=True)
                    deleted_paths.append(sub.replace("\\", "/"))
                    
    # 6. Cleanup obsolete runners
    obsolete_runners = ["run_stage70_pipeline.py"]
    for r in obsolete_runners:
        if os.path.exists(r):
            os.remove(r)
            deleted_paths.append(r)
            print(f"     Removed obsolete runner: {r}")
            
    # 7. Write STAGE77_CLEANUP_MANIFEST.json
    manifest = {
        "stage": 77,
        "cleanup_description": "Clean removal of obsolete Stages 1-70 experiment history with strict preservation of shared infrastructure and Stage 71-76 models",
        "summary": {
            "total_deleted_paths": len(deleted_paths),
            "total_preserved_critical_files": len(preserved_records)
        },
        "preserved_shared_assets": preserved_records,
        "deleted_paths": deleted_paths
    }
    
    out_manifest = "results/stage77/STAGE77_CLEANUP_MANIFEST.json"
    with open(out_manifest, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n  Cleanup complete. Saved manifest to {out_manifest}")
    print(f"  Total deleted paths: {len(deleted_paths)}")

if __name__ == "__main__":
    main()
