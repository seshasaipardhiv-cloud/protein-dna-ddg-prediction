"""
Stage 88 - Script 07: Cryptographic Freeze & Hash Audit
Freezes all Stage 88 code, configurations, data inputs, and model artifacts
using SHA-256 cryptographic hashes prior to benchmark evaluation.
Outputs:
   results/stage88/STAGE88_FROZEN_CONFIG.json
   results/stage88/STAGE88_CONFIG_HASH.txt
"""
import os
import sys
import json
import hashlib

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("================================================================================")
    print("STAGE 88: STEP 7.1 — CRYPTOGRAPHIC FREEZE & HASH AUDIT")
    print("================================================================================\n")
    os.makedirs("results/stage88", exist_ok=True)
    
    files_to_hash = [
        "scripts/stage88/00_step0_quick_gates.py",
        "scripts/stage88/01_step1_pool_and_splits.py",
        "scripts/stage88/02_step2_retrain_stage76.py",
        "scripts/stage88/03_step3_homology_channel.py",
        "scripts/stage88/04_step4_conservation_features.py",
        "scripts/stage88/05_step5_tail_bound.py",
        "scripts/stage88/06_step6_ensemble_and_gate.py",
        "scripts/stage88/99_final_benchmark.py",
        "results/stage88/STAGE88_PSTAR_POOL.csv",
        "results/stage88/STAGE88_CHAIN_CLUSTERS.csv",
        "results/stage88/STAGE88_HOMOLOGY_FEATURES.csv",
        "results/stage88/STAGE88_CONSERVATION_FEATURES.csv",
        "results/stage88/STAGE88_SHIFT_AUDIT.csv",
        "results/stage88/STAGE88_ENSEMBLE_GATING.csv"
    ]
    
    hashes = {}
    for f in files_to_hash:
        if os.path.exists(f):
            h = compute_sha256(f)
            hashes[f] = h
            print(f"  SHA-256: {h[:16]}...  {f}")
        else:
            print(f"  [WARNING] File missing: {f}")
            
    # Load hyperparameter configurations
    with open("results/stage88/STAGE88_STEP3_HOMOLOGY.json") as f:
        step3_cfg = json.load(f)['best_configuration']
        
    with open("results/stage88/STAGE88_STEP4_CONSERVATION.json") as f:
        step4_cfg = json.load(f)
        
    with open("results/stage88/STAGE88_STEP6_ENSEMBLE.json") as f:
        step6_cfg = json.load(f)
        
    frozen_config = {
        "stage": 88,
        "title": "Stage 88: Full Modeling & Hypothesis-Driven Repair",
        "reference_champion": {
            "stage": 76,
            "benchmark_sse": 1010.6647,
            "capital_r2": 0.300099,
            "mae": 0.7051,
            "rmse": 1.0176
        },
        "step1_pool": {
            "n_mutations": 2146,
            "n_complexes": 458,
            "v30_clusters": 197,
            "v70_clusters": 260
        },
        "step2_retrained_stage76": {
            "v70_delta_sse": -1108.46,
            "v30_delta_sse": -1073.64,
            "status": "PASS_LEARNING_CURVE"
        },
        "step3_homology_channel": {
            "weight": step3_cfg['w'],
            "id_threshold": step3_cfg['id_thresh'],
            "status": step3_cfg['status'],
            "v70_delta_sse": step3_cfg['dsse_v70']
        },
        "step4_conservation_channel": {
            "model": "ESM-2 (esm2_t6_8M_UR50D) + PSSM",
            "alpha": step4_cfg['best_configuration']['alpha'],
            "cap": step4_cfg['best_configuration']['cap'],
            "accepted_features": step4_cfg['accepted_features'],
            "v70_delta_sse": step4_cfg['best_configuration']['dsse_v70'],
            "v30_delta_sse": step4_cfg['best_configuration']['dsse_v30']
        },
        "step5_tail_bound": {
            "status": "SKIPPED_BELOW_COVERAGE_THRESHOLD",
            "coverage_pct": 28.2
        },
        "step6_ensemble_gating": {
            "qualifying_channels": step6_cfg['qualifying_channels'],
            "weights": step6_cfg['ensemble_weights'],
            "v70_delta_sse": step6_cfg['ensemble_v70_results']['Delta_SSE'],
            "v70_ci_95": step6_cfg['ensemble_v70_results']['Bootstrap_CI_95'],
            "v30_delta_sse": step6_cfg['ensemble_v30_results']['Delta_SSE']
        },
        "file_hashes": hashes
    }
    
    with open("results/stage88/STAGE88_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_config, f, indent=2)
        
    with open("results/stage88/STAGE88_CONFIG_HASH.txt", "w") as f:
        for f_path, h_val in hashes.items():
            f.write(f"{h_val}  {f_path}\n")
            
    print("\nSaved Cryptographic Freeze:")
    print("  results/stage88/STAGE88_FROZEN_CONFIG.json")
    print("  results/stage88/STAGE88_CONFIG_HASH.txt")
    print("================================================================================\n")

if __name__ == '__main__':
    main()
