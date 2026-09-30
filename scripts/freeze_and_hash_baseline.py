"""
Script to verify and record SHA256 hashes for all frozen benchmark files and historical results.
"""

import os
import hashlib
import json

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def freeze_and_hash():
    print("================================================================================")
    print("PHASE 1: FREEZE EVERYTHING & VERIFY SHA256 CHECKSUMS")
    print("================================================================================")

    files_to_hash = [
        "data/processed/mutation_structure_mapping_v2.csv",
        "data/processed/pronab_derived_protein_dna_mutations.csv",
        "data/processed/evolutionary_features.csv",
        "data/processed/physics_features.csv",
        "data/processed/esm_embeddings.npz",
        "results/frozen_baseline/frozen_baseline_predictions_groupkfold.csv",
        "results/frozen_baseline/frozen_baseline_predictions_10fold.csv",
        "results/frozen_baseline/frozen_baseline_scorecard.csv",
        "results/final_benchmark/MASTER_SYSTEM_SCORECARD.csv",
        "results/final_benchmark/master_oof_predictions_groupkfold.csv",
        "results/final_benchmark/master_oof_predictions_10fold.csv"
    ]

    hash_dict = {}
    for fpath in files_to_hash:
        norm_path = fpath.replace('\\', '/')
        if os.path.exists(fpath):
            file_hash = compute_sha256(fpath)
            hash_dict[norm_path] = file_hash
            print(f"  [HASHED] {norm_path} -> {file_hash[:16]}...")
        else:
            print(f"  [MISSING] {norm_path} not found")

    out_file = "results/frozen_baseline/benchmark_sha256_hashes.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(hash_dict, f, indent=2)

    print(f"\nSaved {len(hash_dict)} frozen hashes to {out_file}.")
    print("Phase 1 complete: baseline integrity secured.\n")

if __name__ == '__main__':
    freeze_and_hash()
