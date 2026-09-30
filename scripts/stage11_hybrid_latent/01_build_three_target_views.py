"""
Stage 11 - Step 1: Build Three Target Views (Training Pool)
===========================================================
Per Section 3 of Stage 11 Mission:
  - For every training observation (N = 850 in stage4_train_dataset.parquet):
      Target A — Raw:
        y_raw (primary supervised target)
      Target B — Replicate Consensus:
        y_consensus (trimmed/consensus mean across repeated measurements)
      Target C — Empirical-Bayes Latent Target:
        y_latent and sigma_latent (from Stage 10.5 variance model)
  - Records shrinkage weight w_eb, posterior uncertainty, and confidence tier.
  - Strictly enforces zero benchmark contamination.
  - Outputs:
      data/stage11/stage11_target_views_train.parquet
      results/stage11/target_views_summary.json
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 11 - STEP 1: BUILD THREE TARGET VIEWS")
    print("=" * 80)

    out_data_dir = "data/stage11"
    out_res_dir = "results/stage11"
    os.makedirs(out_data_dir, exist_ok=True)
    os.makedirs(out_res_dir, exist_ok=True)

    tr_path = "data/unified_2026/stage4/manifests/stage4_train_dataset.parquet"
    latent_path = "results/stage10_5/latent_consensus_targets.parquet"
    bm_path = "data/unified_2026/stage4/manifests/stage4_benchmark_dataset.parquet"

    assert os.path.exists(tr_path), f"Missing {tr_path}"
    assert os.path.exists(latent_path), f"Missing {latent_path}"
    assert os.path.exists(bm_path), f"Missing {bm_path}"

    df_tr = pd.read_parquet(tr_path)
    df_latent = pd.read_parquet(latent_path)
    df_bm = pd.read_parquet(bm_path)

    n_tr = len(df_tr)
    n_bm = len(df_bm)
    print(f"Loaded training manifest: N={n_tr} rows")
    print(f"Loaded benchmark manifest: N={n_bm} rows (for leakage check only)")

    # Anti-leakage verification: zero benchmark PDBs in training
    bm_pdbs = set(df_bm['pdb_id'].dropna().unique())
    tr_pdbs = set(df_tr['pdb_id'].dropna().unique())
    overlap_pdbs = bm_pdbs.intersection(tr_pdbs)
    print(f"PDB Overlap Check: {len(overlap_pdbs)} overlapping PDBs")
    assert len(overlap_pdbs) == 0, f"Critical leakage! Found overlapping PDBs: {overlap_pdbs}"

    # Merge latent consensus targets with training set on canonical_mutation_key
    df_merged = pd.merge(
        df_tr[['mutation_id', 'canonical_mutation_key', 'pdb_id', 'mutation_class', 'ddg', 'fold']],
        df_latent[['canonical_mutation_key', 'n_observations', 'consensus_mean', 'consensus_median',
                   'consensus_trimmed_mean', 'consensus_eb_posterior_mean', 'eb_shrinkage_weight',
                   'posterior_uncertainty', 'sample_std', 'sample_variance', 'between_source_dispersion']],
        on='canonical_mutation_key',
        how='left'
    )

    assert len(df_merged) == n_tr, f"Row count changed after merge: {len(df_merged)} != {n_tr}"

    # Construct the three target views:
    # Target A: Raw
    y_raw = df_merged['ddg'].values.astype(float)

    # Target B: Replicate consensus (trimmed mean if available, else median or raw)
    y_consensus = np.where(
        df_merged['n_observations'] >= 2,
        df_merged['consensus_trimmed_mean'],
        y_raw
    )

    # Target C: Empirical-Bayes latent target
    y_latent = np.where(
        df_merged['n_observations'] >= 2,
        df_merged['consensus_eb_posterior_mean'],
        y_raw
    )
    sigma_latent = np.where(
        df_merged['n_observations'] >= 2,
        df_merged['posterior_uncertainty'],
        np.sqrt(1.0757) # prior uncertainty if single observation
    )

    # Confidence tiering
    # HIGH: n >= 3, sample_std <= 0.50
    # MEDIUM: n >= 2, sample_std <= 1.00
    # LOW: n == 1 or high variance
    cond_high = (df_merged['n_observations'] >= 3) & (df_merged['sample_std'] <= 0.50)
    cond_med = (df_merged['n_observations'] >= 2) & (df_merged['sample_std'] <= 1.00) & (~cond_high)
    confidence_tier = np.where(cond_high, "HIGH", np.where(cond_med, "MEDIUM", "LOW"))

    df_targets = pd.DataFrame({
        'mutation_id': df_merged['mutation_id'],
        'canonical_mutation_key': df_merged['canonical_mutation_key'],
        'pdb_id': df_merged['pdb_id'],
        'mutation_class': df_merged['mutation_class'],
        'fold': df_merged['fold'],
        # Target A: Raw
        'y_raw': y_raw,
        # Target B: Replicate Consensus
        'y_consensus': y_consensus,
        # Target C: Empirical-Bayes Latent
        'y_latent': y_latent,
        'sigma_latent': sigma_latent,
        # Diagnostics
        'n_observations': df_merged['n_observations'].fillna(1).astype(int),
        'has_replicates': (df_merged['n_observations'] >= 2).values,
        'eb_shrinkage_weight': df_merged['eb_shrinkage_weight'].fillna(1.0).values,
        'sample_std': df_merged['sample_std'].fillna(0.0).values,
        'confidence_tier': confidence_tier
    })

    out_parquet = os.path.join(out_data_dir, "stage11_target_views_train.parquet")
    df_targets.to_parquet(out_parquet, index=False)
    print(f"\nSaved Target Views Parquet: {out_parquet}")

    # Summary statistics
    n_reps = int(np.sum(df_targets['has_replicates']))
    tier_counts = df_targets['confidence_tier'].value_counts().to_dict()

    summary = {
        "n_training_samples": n_tr,
        "n_with_replicates": n_reps,
        "pct_with_replicates": round(n_reps / n_tr * 100, 2),
        "target_A_raw_mean": round(float(np.mean(y_raw)), 4),
        "target_A_raw_std": round(float(np.std(y_raw)), 4),
        "target_B_consensus_mean": round(float(np.mean(y_consensus)), 4),
        "target_B_consensus_std": round(float(np.std(y_consensus)), 4),
        "target_C_latent_mean": round(float(np.mean(y_latent)), 4),
        "target_C_latent_std": round(float(np.std(y_latent)), 4),
        "confidence_tier_counts": tier_counts,
        "benchmark_leakage_status": "CLEAN (0 benchmark PDBs)"
    }

    out_json = os.path.join(out_res_dir, "target_views_summary.json")
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"Saved Target Views Summary: {out_json}")

    print("\nTarget Views Breakdown:")
    print(f"  Total Samples:        {n_tr}")
    print(f"  With Replicates:      {n_reps} ({summary['pct_with_replicates']}%)")
    print(f"  Confidence Tiers:     {tier_counts}")
    print(f"  Mean y_raw:           {summary['target_A_raw_mean']:.4f}")
    print(f"  Mean y_latent:        {summary['target_C_latent_mean']:.4f}")
    print("=" * 80)

if __name__ == '__main__':
    main()
