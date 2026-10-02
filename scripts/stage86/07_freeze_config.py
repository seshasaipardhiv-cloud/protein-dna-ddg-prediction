"""
Stage 86 - Script 07: Freeze Configuration & Cryptographic Integrity Hashes
Freezes the entire Stage 86 architecture:
- Champion Model: Candidate 4 (Dual-Composite Model: Hierarchical Partial-Pooling Offset + Invariant Safe Gate)
- Scale-free invariant features (14 channels, no raw energy scales)
- Stage 82 mathematical gating threshold (tau* = 0.700, alpha* = 0.30, cap = 0.8926 kcal/mol)
- Benchmark constants (N=976, 93 complexes, SST=1444.0118, Stage 76 SSE=1010.6647)
- Fresh Untouched Holdout constants (N=574, 126 complexes, SST=714.6897)
- Computes SHA-256 hashes for all Stage 86 scripts and result tables.
Outputs:
  results/stage86/STAGE86_FROZEN_CONFIG.json
  results/stage86/STAGE86_CONFIG_HASH.txt
"""
import os
import sys
import json
import hashlib
import pandas as pd

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=== Stage 86 - Step 07: Freeze Configuration & Cryptographic Hashes ===")
    os.makedirs("results/stage86", exist_ok=True)
    
    # 1. Load Leaderboard and Holdout Audit
    with open("results/stage86/STAGE86_FRESH_HOLDOUT_AUDIT.json", "r") as f:
        holdout_audit = json.load(f)
        
    df_lb = pd.read_csv("results/stage86/STAGE86_CANDIDATE_LEADERBOARD.csv")
    champ_row = df_lb.iloc[0]
    
    frozen_config = {
        "stage": 86,
        "system_name": "Stage 86 Dual-Composite Invariant Transport & Hierarchical Partial-Pooling Model",
        "champion_architecture": champ_row['Candidate Model'],
        "development_performance": {
            "complex_oof_sse": float(champ_row['Complex OOF SSE']),
            "capital_r2": float(champ_row['Capital R2']),
            "mae": float(champ_row['MAE']),
            "rmse": float(champ_row['RMSE']),
            "delta_sse_vs_stage76": float(champ_row['Delta SSE vs Stage 76'])
        },
        "governance_and_rules": {
            "rule_1": "Benchmark labels are never read by development code. Final benchmark scored once per frozen config.",
            "rule_2": "Candidate must beat Stage 76 on nested LOCO/GroupKFold by complex.",
            "rule_3": "Default behavior is DEFER to Stage 76. Modifications occur solely through fixed safe gate.",
            "rule_4": "No residual-stack variants unless specifically targeting identified variance source."
        },
        "phase_1_noise_ceiling": {
            "pooled_measurement_noise_std_kcal_mol": 1.1552,
            "intraclass_correlation_icc": 0.3063,
            "expected_max_achievable_capital_r2": 0.3063,
            "between_complex_variance_pct": 57.3,
            "within_complex_variance_pct": 42.7
        },
        "phase_3_invariant_features": [
            "event_net_contacts", "event_net_hbonds", "event_net_salt_bridges",
            "event_rewired", "event_phosphate_change", "event_base_change",
            "charge_delta", "charge_abs_change", "sasa_ratio_bounded",
            "conformer_reliability", "physical_consistency",
            "rank_backbone_displacement", "rank_sidechain_displacement", "rank_energy_norm"
        ],
        "phase_4_hierarchical_offset_params": {
            "shrinkage_variance_ratio": 1.19 / 3.5,
            "loco_damping": 0.15,
            "max_bounded_offset_kcal_mol": 0.3289
        },
        "phase_5_safe_gating_params": {
            "optimal_threshold_tau": 0.700,
            "optimal_damping_alpha": 0.30,
            "quantile_cap_kcal_mol": 0.8926,
            "worst_complex_degradation_bound_kcal_mol2": 0.8937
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
        "fresh_holdout_constants": {
            "n_samples": holdout_audit['holdout_size_samples'],
            "n_complexes": holdout_audit['holdout_complexes'],
            "sst": holdout_audit['sst_holdout'],
            "sha256_parquet": holdout_audit['sha256_parquet']
        }
    }
    
    with open("results/stage86/STAGE86_FROZEN_CONFIG.json", "w") as f:
        json.dump(frozen_config, f, indent=2)
    print("  Saved results/stage86/STAGE86_FROZEN_CONFIG.json")
    
    # 2. Compute Hashes
    tracked_files = [
        "results/stage86/STAGE86_FRESH_HOLDOUT.parquet",
        "results/stage86/STAGE86_FRESH_HOLDOUT.csv",
        "results/stage86/STAGE86_FRESH_HOLDOUT_AUDIT.json",
        "results/stage86/STAGE86_LABEL_AUDIT.json",
        "results/stage86/STAGE86_VARIANCE_DECOMPOSITION.csv",
        "results/stage86/STAGE86_NOISE_CEILING_REPORT.md",
        "results/stage86/STAGE86_EXPANDED_DATASET.csv",
        "results/stage86/STAGE86_LEARNING_CURVE.csv",
        "results/stage86/STAGE86_FEATURE_SHIFT_AUDIT.csv",
        "results/stage86/STAGE86_INVARIANT_FEATURES.csv",
        "results/stage86/STAGE86_HIERARCHICAL_MODEL.csv",
        "results/stage86/STAGE86_SAFE_GATING.csv",
        "results/stage86/STAGE86_ERROR_CORRELATION.csv",
        "results/stage86/STAGE86_CONFORMAL_UNCERTAINTY.json",
        "results/stage86/STAGE86_CANDIDATE_LEADERBOARD.csv",
        "results/stage86/STAGE86_FROZEN_CONFIG.json"
    ]
    scripts = sorted([os.path.join("scripts/stage86", f) for f in os.listdir("scripts/stage86") if f.endswith(".py")])
    tracked_files.extend(scripts)
    
    hash_lines = [
        "========================================================================================",
        "STAGE 86 CRYPTOGRAPHIC INTEGRITY REGISTRY (SHA-256 CHECKSUMS)",
        "========================================================================================",
        ""
    ]
    for fpath in tracked_files:
        if os.path.exists(fpath):
            hval = sha256_file(fpath)
            hash_lines.append(f"{hval}  {fpath}")
            
    with open("results/stage86/STAGE86_CONFIG_HASH.txt", "w") as f:
        f.write("\n".join(hash_lines) + "\n")
        
    print(f"  Computed SHA-256 hashes for {len(tracked_files)} artifacts & scripts.")
    print("  Saved results/stage86/STAGE86_CONFIG_HASH.txt")

if __name__ == '__main__':
    main()
