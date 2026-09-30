"""
Stage 4 - Step 4: Sequence Clustering & Protein-Family Holdout Validation
========================================================================
Clusters the 1,180 training pool sequences at >=90%, >=80%, and >=70% sequence identity.
Evaluates GroupKFold using sequence clusters vs individual PDBs for baseline models.

Outputs:
- data/expanded/training_pool_sequence_clusters.csv
- results/stage4/family_holdout_validation.csv
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from scripts.stage2.train_models import compute_metrics

def compute_pairwise_identity(seq1, seq2, aligner):
    """Compute global sequence identity percentage between two sequences."""
    if seq1 == seq2:
        return 1.0
    len1, len2 = len(seq1), len(seq2)
    # Fast length ratio pre-filter
    min_len = min(len1, len2)
    max_len = max(len1, len2)
    if min_len / max_len < 0.65:
        return float(min_len / max_len)
    
    score = aligner.score(seq1, seq2)
    ident = score / min_len
    return min(1.0, max(0.0, ident))

def cluster_sequences(seq_dict, threshold=0.80):
    """Connected component clustering at sequence identity threshold."""
    keys = list(seq_dict.keys())
    n = len(keys)
    parent = list(range(n))
    
    def find(i):
        path = []
        while parent[i] != i:
            path.append(i)
            i = parent[i]
        for node in path:
            parent[node] = i
        return i

    def union(i, j):
        root_i = find(i)
        root_j = find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    aligner = PairwiseAligner()
    aligner.mode = 'global'
    aligner.match_score = 1.0
    aligner.mismatch_score = 0.0
    aligner.open_gap_score = -0.5
    aligner.extend_gap_score = -0.1

    print(f"Clustering {n} unique sequences at >= {int(threshold*100)}% identity...")
    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            seq_i = seq_dict[keys[i]]
            seq_j = seq_dict[keys[j]]
            ident = compute_pairwise_identity(seq_i, seq_j, aligner)
            if ident >= threshold:
                union(i, j)

    clusters = {}
    for i in range(n):
        root = find(i)
        clusters[keys[i]] = f"cluster_{int(threshold*100)}_{root}"
    
    n_unique_clusters = len(set(clusters.values()))
    print(f"  -> Reduced {n} sequences to {n_unique_clusters} clusters at {int(threshold*100)}% identity.")
    return clusters

def main():
    print("=" * 75)
    print("STAGE 4 - STEP 4: SEQUENCE CLUSTERING & FAMILY-HOLDOUT VALIDATION")
    print("=" * 75)

    df_tr = pd.read_csv("data/expanded/expanded_train_pool.csv")
    with open("data/temp/rcsb_metadata_cache.json", "r") as f:
        rcsb_cache = json.load(f)

    # Extract clean sequences for each unique PDB-chain
    seq_map = {}
    for idx, r in df_tr.iterrows():
        p = str(r['pdb_id']).upper().strip()
        c = str(r['protein_chain']).upper().strip()
        key = f"{p}_{c}"
        if key not in seq_map:
            pinfo = rcsb_cache.get(p, {})
            chains = pinfo.get('chains', {})
            s = ""
            if c in chains and chains[c].get('seq'):
                s = chains[c]['seq']
            else:
                for ch_id, ch_info in chains.items():
                    if ch_info.get('seq') and ch_info.get('type', '').lower().find('protein') != -1:
                        s = ch_info['seq']
                        break
            if not s:
                s = "A" * 100  # Fallback
            seq_map[key] = s

    print(f"Total unique PDB-chains in training pool: {len(seq_map)}")

    # Perform clustering at 90%, 80%, 70%
    clusters_90 = cluster_sequences(seq_map, threshold=0.90)
    clusters_80 = cluster_sequences(seq_map, threshold=0.80)
    clusters_70 = cluster_sequences(seq_map, threshold=0.70)

    # Map back to training pool dataframe
    df_tr['pdb_chain'] = df_tr['pdb_id'].str.upper().str.strip() + '_' + df_tr['protein_chain'].str.upper().str.strip()
    df_tr['cluster_90'] = df_tr['pdb_chain'].map(clusters_90)
    df_tr['cluster_80'] = df_tr['pdb_chain'].map(clusters_80)
    df_tr['cluster_70'] = df_tr['pdb_chain'].map(clusters_70)

    cluster_csv = "data/expanded/training_pool_sequence_clusters.csv"
    df_tr[['canon_key', 'pdb_id', 'protein_chain', 'mutation', 'cluster_90', 'cluster_80', 'cluster_70']].to_csv(cluster_csv, index=False)
    print(f"Saved sequence clusters mapping to: {cluster_csv}")

    # ------------------------------------------------------------------
    # Compare GroupKFold across PDB vs Sequence Clusters
    # ------------------------------------------------------------------
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    X_phys = tr_feats['phys_feats']
    y = tr_feats['y']

    group_schemes = [
        ("PDB GroupKFold (Individual PDBs)", df_tr['pdb_id']),
        ("Cluster GroupKFold (>=90% Identity)", df_tr['cluster_90']),
        ("Cluster GroupKFold (>=80% Identity)", df_tr['cluster_80']),
        ("Cluster GroupKFold (>=70% Identity)", df_tr['cluster_70']),
    ]

    results = []
    print("\nRunning Cross-Validation across grouping schemes (Physics-Only XGBoost)...")
    for name, groups in group_schemes:
        gkf = GroupKFold(n_splits=5)
        oof_preds = np.zeros(len(y))
        
        for fold, (train_idx, val_idx) in enumerate(gkf.split(X_phys, y, groups)):
            scaler = StandardScaler()
            X_tr_sc = scaler.fit_transform(X_phys[train_idx])
            X_val_sc = scaler.transform(X_phys[val_idx])
            
            model = XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8, random_state=42+fold)
            model.fit(X_tr_sc, y[train_idx])
            oof_preds[val_idx] = model.predict(X_val_sc)

        metrics = compute_metrics(y, oof_preds)
        n_grps = groups.nunique()
        results.append({
            "Grouping_Scheme": name,
            "Unique_Groups": n_grps,
            "Pearson_r": round(metrics['Pearson_r'], 4),
            "Spearman_rho": round(metrics['Spearman_rho'], 4),
            "R2": round(metrics['R2'], 4),
            "MAE": round(metrics['MAE'], 4),
            "RMSE": round(metrics['RMSE'], 4)
        })
        print(f"  {name} ({n_grps} groups): r={metrics['Pearson_r']:.4f}, R²={metrics['R2']:.4f}, MAE={metrics['MAE']:.4f}")

    df_res = pd.DataFrame(results)
    out_csv = "results/stage4/family_holdout_validation.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Family-holdout validation results saved to {out_csv}")

if __name__ == "__main__":
    main()
