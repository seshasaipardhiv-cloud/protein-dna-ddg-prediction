"""
Stage 87 - Script 07: Freeze Configuration & Compute Cryptographic Hashes
Freezes Candidate configuration and verifies cryptographic integrity of all Stage 87 scripts and data assets.
"""
import os
import sys
import json
import glob
import hashlib

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 87 - Step 07: Freeze Configuration & SHA-256 Hashes ===")
    os.makedirs("results/stage87", exist_ok=True)
    
    frozen_config = {
        "stage": 87,
        "system_name": "Stage 87 Rigorous Biophysical Audit, Noise Ceiling Reconciliation & Pure Deferral Benchmark",
        "champion_architecture": "Candidate 2: Pure Deferral Champion (100% Defer to Stage 76 on Benchmark)",
        "phase_a1_reconciliation": {
            "true_measurement_noise_std_kcal_mol": 0.3070,
            "true_measurement_noise_variance": 0.0943,
            "true_benchmark_sse_floor": 92.01,
            "stage86_flawed_noise_variance": 1.3346,
            "variance_shares": {
                "between_complex_pct": 49.68,
                "mutation_within_complex_pct": 45.58,
                "source_bias_pct": 0.12,
                "residual_replicate_noise_pct": 4.75
            }
        },
        "phase_a2_rebuilt_fresh_holdout": {
            "n_samples": 208,
            "n_complexes": 39,
            "sst": 275.2143,
            "sequence_homology_cutoff": "< 30% global identity to all training and benchmark chains",
            "coverage_cutoff": ">= 70% alignment coverage",
            "sha256_parquet": compute_sha256("results/stage87/STAGE87_REBUILT_FRESH_HOLDOUT.parquet"),
            "sha256_csv": compute_sha256("results/stage87/STAGE87_REBUILT_FRESH_HOLDOUT.csv")
        },
        "phase_b_within_complex_ranking": {
            "benchmark_mean_per_complex_spearman": 0.5000,
            "benchmark_median_per_complex_spearman": 0.6099,
            "benchmark_r2_within": 0.0803
        },
        "benchmark_constants": {
            "n_samples": 976,
            "n_complexes": 93,
            "sst": 1444.0118,
            "stage76_sse": 1010.6647,
            "stage76_r2": 0.300099,
            "stage76_mae": 0.7051,
            "stage76_rmse": 1.0176,
            "stage76_pearson_r": 0.5499
        },
        "governance_rules": {
            "hard_rule_1": "Benchmark labels are not touched until the final frozen scoring.",
            "hard_rule_2": "Every claim must be backed by a script and a number; every derived number must reconcile.",
            "hard_rule_3": "Default behavior is DEFER to Stage 76."
        }
    }
    
    with open("results/stage87/STAGE87_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_config, f, indent=2)
    print("  Saved results/stage87/STAGE87_FROZEN_CONFIG.json")
    
    # Hash all scripts and results in Stage 87
    files_to_hash = sorted(
        glob.glob("scripts/stage87/*.py") +
        glob.glob("results/stage87/*.csv") +
        glob.glob("results/stage87/*.parquet") +
        glob.glob("results/stage87/*.json")
    )
    
    hash_lines = []
    for fp in files_to_hash:
        h = compute_sha256(fp)
        hash_lines.append(f"{h}  {fp}")
        
    with open("results/stage87/STAGE87_CONFIG_HASH.txt", "w") as f:
        f.write("\n".join(hash_lines) + "\n")
    print(f"  Hashed {len(files_to_hash)} files into results/stage87/STAGE87_CONFIG_HASH.txt")

if __name__ == '__main__':
    main()
