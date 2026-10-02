"""
Stage 84 - Script 18: Freeze Configuration and Cryptographic Integrity Hashes
Freezes the entire Stage 84 literature-native architecture:
- Selected champion architecture: Model B (ExtraTrees Physical Regressor)
- All 82 literature features across the 5 independent channels
- Development pool specifications (2,146 mutations across 458 complexes)
- Benchmark constants (N=976, 93 complexes, SST=1444.0118)
- Generates SHA-256 cryptographic hashes of all scripts and feature tables.
Outputs:
  results/stage84/STAGE84_FROZEN_CONFIG.json
  results/stage84/STAGE84_CONFIG_HASH.txt
"""
import os
import sys
import json
import hashlib
import pandas as pd

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 84 - Step 18: Freeze Configuration & Cryptographic Hashes ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Model Selection Audit
    with open("results/stage84/STAGE84_MODEL_SELECTION.json", "r") as f:
        model_selection = json.load(f)
        
    with open("results/stage84/STAGE84_LEAKAGE_AUDIT.json", "r") as f:
        leakage_audit = json.load(f)
        
    # 2. Build Frozen Configuration
    frozen_config = {
        "stage": 84,
        "system_name": "Literature-Native Protein-DNA ddG Reconstruction",
        "scientific_basis": [
            "mCSM-NA (Pires & Ascher, 2017) - Atomic Graph Signatures",
            "mmCSM-NA (Pires et al., 2020) - Mutant Structure & Graph Deltas",
            "SAMPDI (Peng et al., 2018) - Molecular Mechanics & Solvation",
            "PremPDI (Zhang et al., 2020) - Empirical Force Field & Packing",
            "PDA-MutPred (2026) - Biophysical Class-Specific Regressors",
            "DeepPNI (2024/2025) - Relational 6-Edge Atomic Graph",
            "Flex-ddG (Barlow et al., 2018) - Local Structural Relaxation"
        ],
        "champion_model": model_selection["champion_model"],
        "champion_oof_sse": model_selection["champion_performance"]["complex_oof_sse"],
        "benchmark_constants": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": 1444.0118,
            "stage76_sse": 1010.6647,
            "stage76_r2": 0.300099,
            "stage76_mae": 0.7051,
            "stage76_rmse": 1.0176
        },
        "acceptance_criteria": {
            "target_sse": 1010.6647,
            "target_r2": 0.300099,
            "long_term_target_r2": 0.40,
            "long_term_target_sse": 866.4071,
            "evaluation_rule": "SSE < 1010.6647 required to declare victory."
        },
        "datasets": {
            "dev_pool_path": "results/stage84/STAGE84_DEV_ONLY_OOF.csv",
            "dev_mutations": 2146,
            "dev_complexes": 458,
            "benchmark_lockbox": "data/stage78_secure_benchmark_labels/benchmark_labels.parquet"
        },
        "firewall_audit": {
            "firewall_intact": leakage_audit["firewall_intact"],
            "overlapping_complexes": leakage_audit["overlapping_complexes"]
        }
    }
    
    with open("results/stage84/STAGE84_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_config, f, indent=2)
    print("  Saved results/stage84/STAGE84_FROZEN_CONFIG.json")
    
    # 3. Compute Cryptographic Hashes
    tracked_files = [
        "results/stage84/STAGE84_DEV_ONLY_OOF.csv",
        "results/stage84/STAGE84_MUTANT_STRUCTURE.csv",
        "results/stage84/STAGE84_MUTANT_STRUCTURE_QC.csv",
        "results/stage84/STAGE84_ATOMIC_GRAPH.csv",
        "results/stage84/STAGE84_GRAPH_DELTA.csv",
        "results/stage84/STAGE84_PHYSICS_ENERGY.csv",
        "results/stage84/STAGE84_DYNAMICS_NETWORK.csv",
        "results/stage84/STAGE84_SEQUENCE_FEATURES.csv",
        "results/stage84/STAGE84_DNA_FEATURES.csv",
        "results/stage84/STAGE84_CLASS_ASSIGNMENTS.csv",
        "results/stage84/STAGE84_DEEPPNI_GRAPH.csv",
        "results/stage84/STAGE84_CHANNEL_COMPARISON.csv",
        "results/stage84/STAGE84_INFORMATION_CEILING.csv",
        "results/stage84/STAGE84_INCREMENTAL_ABLATION.csv",
        "results/stage84/STAGE84_COMPLEX_HELDOUT.csv",
        "results/stage84/STAGE84_OOF_PREDICTIONS.csv",
        "results/stage84/STAGE84_MODEL_SELECTION.json",
        "results/stage84/STAGE84_LEAKAGE_AUDIT.json",
        "results/stage84/STAGE84_FROZEN_CONFIG.json"
    ]
    
    scripts = sorted([os.path.join("scripts/stage84", f) for f in os.listdir("scripts/stage84") if f.endswith(".py")])
    tracked_files.extend(scripts)
    
    hash_lines = [
        "========================================================================================",
        "STAGE 84 CRYPTOGRAPHIC INTEGRITY REGISTRY (SHA-256 CHECKSUMS)",
        "========================================================================================",
        ""
    ]
    
    for fpath in tracked_files:
        if os.path.exists(fpath):
            hval = sha256_file(fpath)
            hash_lines.append(f"{hval}  {fpath}")
            
    with open("results/stage84/STAGE84_CONFIG_HASH.txt", "w") as f:
        f.write("\n".join(hash_lines) + "\n")
        
    print(f"  Computed SHA-256 hashes for {len(tracked_files)} artifacts & scripts.")
    print("  Saved results/stage84/STAGE84_CONFIG_HASH.txt")

if __name__ == '__main__':
    main()
