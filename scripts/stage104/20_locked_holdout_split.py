#!/usr/bin/env python3
"""
STAGE 104 - STEP 20: LOCKED HOLDOUT H & TRAINING POOL T SPLIT
Author: Antigravity AI
Date: October 2026

Mission:
1. Load the clean, non-homologous pool (artifacts/stage104/STAGE104_PURGED_POOL.parquet).
2. Randomly assign ~20% of the remaining clusters (cluster_30) to Holdout H,
   stratified by cluster size (number of mutations), with fixed seed = 42.
3. The remaining ~80% of clusters form Training Pool T.
4. Save T (with labels) to:
   - artifacts/stage104/STAGE104_TRAIN_POOL_T.parquet
   - artifacts/stage104/STAGE104_TRAIN_POOL_T.csv
5. Save H input (unlabeled: no ddg_mean, no labels) to:
   - artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.parquet
   - artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.csv
6. Save H labels to locked lockbox:
   - artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet
   - Compute and record SHA-256 hash in results/stage104/STAGE104_HOLDOUT_H_HASH.txt.
   - Training code may NEVER read this file.
7. Initialize H access governance log:
   - results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json (max_budget = 3, access_count = 0).
Outputs:
  - artifacts/stage104/STAGE104_TRAIN_POOL_T.parquet
  - artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.parquet
  - artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet
  - results/stage104/STAGE104_HOLDOUT_H_HASH.txt
  - results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json
  - results/stage104/STAGE104_STEP3_SUMMARY.json
"""

import os
import json
import hashlib
import numpy as np
import pandas as pd

def sha256_file(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def main():
    print("=" * 80)
    print("STAGE 104 - STEP 20: LOCKED HOLDOUT H & TRAINING POOL T SPLIT")
    print("=" * 80)
    
    os.makedirs("artifacts/stage104", exist_ok=True)
    os.makedirs("results/stage104", exist_ok=True)
    
    # 1. Load purged pool
    purged_path = "artifacts/stage104/STAGE104_PURGED_POOL.parquet"
    assert os.path.exists(purged_path), f"Missing {purged_path}"
    df_pool = pd.read_parquet(purged_path)
    print(f"Loaded clean purged pool: {len(df_pool)} mutations across {df_pool['pdb_id'].nunique()} complexes in {df_pool['cluster_30'].nunique()} clusters.")
    
    # 2. Cluster size stratification
    cluster_counts = df_pool.groupby('cluster_30').size().reset_index(name='n_muts')
    # Rank-based 4 bins
    cluster_counts['size_bin'] = pd.qcut(cluster_counts['n_muts'].rank(method='first'), q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    
    rng = np.random.RandomState(42)
    h_clusters = []
    for b_name, grp in cluster_counts.groupby('size_bin', observed=False):
        n_h = int(np.round(len(grp) * 0.20))
        sampled = rng.choice(grp['cluster_30'].values, size=n_h, replace=False)
        h_clusters.extend(sampled)
        
    h_cluster_set = set(h_clusters)
    t_cluster_set = set(cluster_counts['cluster_30']).difference(h_cluster_set)
    
    df_t = df_pool[df_pool['cluster_30'].isin(t_cluster_set)].copy().reset_index(drop=True)
    df_h = df_pool[df_pool['cluster_30'].isin(h_cluster_set)].copy().reset_index(drop=True)
    
    print("\n" + "=" * 50)
    print("LOCKED HOLDOUT H & TRAINING POOL T BREAKDOWN:")
    print(f"  Total Clusters: {len(cluster_counts)}")
    print(f"  Training Pool T Clusters: {len(t_cluster_set)} ({len(t_cluster_set)/len(cluster_counts)*100:.1f}%)")
    print(f"  Holdout H Clusters:       {len(h_cluster_set)} ({len(h_cluster_set)/len(cluster_counts)*100:.1f}%)")
    print(f"  Training Pool T Mutations: {len(df_t)} across {df_t['pdb_id'].nunique()} complexes")
    print(f"  Holdout H Mutations:       {len(df_h)} across {df_h['pdb_id'].nunique()} complexes")
    print(f"  T ddg_mean: {df_t['ddg_mean'].mean():.4f} +/- {df_t['ddg_mean'].std():.4f} kcal/mol")
    print(f"  H ddg_mean: {df_h['ddg_mean'].mean():.4f} +/- {df_h['ddg_mean'].std():.4f} kcal/mol")
    print("=" * 50)
    
    # 3. Save Training Pool T (with labels)
    t_parquet = "artifacts/stage104/STAGE104_TRAIN_POOL_T.parquet"
    t_csv = "artifacts/stage104/STAGE104_TRAIN_POOL_T.csv"
    df_t.to_parquet(t_parquet, index=False)
    df_t.to_csv(t_csv, index=False)
    print(f"\nSaved Training Pool T: {t_parquet}")
    
    # 4. Save Holdout H Unlabeled (no labels for training models)
    h_unlabeled = df_h.drop(columns=['ddg_mean', 'ddg_std', 'n_replicates']).copy()
    h_unlabeled_parquet = "artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.parquet"
    h_unlabeled_csv = "artifacts/stage104/STAGE104_HOLDOUT_H_UNLABELED.csv"
    h_unlabeled.to_parquet(h_unlabeled_parquet, index=False)
    h_unlabeled.to_csv(h_unlabeled_csv, index=False)
    print(f"Saved Holdout H Unlabeled: {h_unlabeled_parquet}")
    
    # 5. Save Holdout H Labels (Lockbox: protected)
    h_labels = df_h[['mut_key', 'pdb_id', 'chain_id', 'pos', 'wt', 'mut', 'cluster_30', 'ddg_mean', 'ddg_std', 'n_replicates', 'sources']].copy()
    h_labels_parquet = "artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.parquet"
    h_labels_csv = "artifacts/stage104/STAGE104_HOLDOUT_H_LABELS.csv"
    h_labels.to_parquet(h_labels_parquet, index=False)
    h_labels.to_csv(h_labels_csv, index=False)
    
    # Compute SHA-256
    h_hash = sha256_file(h_labels_parquet)
    print(f"Holdout H Labels SHA-256: {h_hash}")
    with open("results/stage104/STAGE104_HOLDOUT_H_HASH.txt", "w") as f:
        f.write(f"{h_hash}  {h_labels_parquet}\n")
        
    # 6. Initialize Holdout H Governance Firewall
    governance = {
        "holdout_name": "Holdout H (Non-homologous, zero benchmark overlap)",
        "firewall_rules": [
            "Training code and feature tuning code may NEVER read STAGE104_HOLDOUT_H_LABELS.parquet",
            "Maximum scoring budget on Holdout H is exactly 3 runs",
            "Every evaluation must be logged with timestamp, model name, and incremented counter"
        ],
        "max_budget": 3,
        "access_count": 0,
        "labels_sha256": h_hash,
        "access_log": []
    }
    gov_path = "results/stage104/STAGE104_HOLDOUT_H_GOVERNANCE.json"
    with open(gov_path, "w") as f:
        json.dump(governance, f, indent=2)
    print(f"Initialized Holdout H Governance: {gov_path} (Budget = 3, Access Count = 0)")
    
    # 7. Summary JSON
    summary = {
        "step": "STEP 3 — Locked holdout H & training pool T split",
        "random_seed": 42,
        "stratification": "Cluster size (mutation count per cluster, 4 bins)",
        "total_clusters": len(cluster_counts),
        "t_clusters": len(t_cluster_set),
        "h_clusters": len(h_cluster_set),
        "t_mutations": len(df_t),
        "h_mutations": len(df_h),
        "t_complexes": int(df_t['pdb_id'].nunique()),
        "h_complexes": int(df_h['pdb_id'].nunique()),
        "t_ddg_mean": float(df_t['ddg_mean'].mean()),
        "t_ddg_std": float(df_t['ddg_mean'].std()),
        "h_ddg_mean": float(df_h['ddg_mean'].mean()),
        "h_ddg_std": float(df_h['ddg_mean'].std()),
        "holdout_labels_sha256": h_hash,
        "max_h_budget": 3
    }
    with open("results/stage104/STAGE104_STEP3_SUMMARY.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Saved results/stage104/STAGE104_STEP3_SUMMARY.json")

if __name__ == '__main__':
    main()
