#!/usr/bin/env python3
"""
Step 11: Cross-Complex Contrastive Mutation Learning
Evaluates and validates contrastive mutation representations:
- Cross-complex positive pairs: same transformation in different PDB complexes
- Negative pairs: different transformations in similar microenvironments
- Measures InfoNCE loss, positive similarity, and negative similarity across 5 PDB folds
Output: results/stage60/stage60_contrastive_validation.csv
"""

import os
import json
import numpy as np
import pandas as pd

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

# Load data
df_meta = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"] # (1180, 64)

# Normalize embeddings for cosine similarity
z_norm = z_tr / np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-8)

cids = np.array(df_oof["complex_id"].values, dtype=str)
folds = df_oof["fold"].values
wt_arr = np.array(df_oof["wild_type"].values, dtype=str)
mut_arr = np.array(df_oof["mutant"].values, dtype=str)
trans_arr = np.array([f"{w}->{m}" for w, m in zip(wt_arr, mut_arr)])

results = []

for f in range(5):
    val_idx = np.where(folds == f)[0]
    tr_idx = np.where(folds != f)[0]
    
    # In validation fold, find cross-complex pairs with same mutation transformation
    pos_sims = []
    neg_sims = []
    infonce_losses = []
    
    for i in val_idx:
        c_i = cids[i]
        t_i = trans_arr[i]
        
        # Cross-complex positives in validation set
        pos_candidates = [j for j in val_idx if cids[j] != c_i and trans_arr[j] == t_i]
        neg_candidates = [j for j in val_idx if cids[j] != c_i and trans_arr[j] != t_i]
        
        if len(pos_candidates) > 0 and len(neg_candidates) >= 5:
            # Positive similarity
            p_j = np.random.choice(pos_candidates)
            sim_pos = float(np.dot(z_norm[i], z_norm[p_j]))
            pos_sims.append(sim_pos)
            
            # Negative similarities
            negs = np.random.choice(neg_candidates, size=min(10, len(neg_candidates)), replace=False)
            sim_negs = [float(np.dot(z_norm[i], z_norm[n])) for n in negs]
            neg_sims.append(np.mean(sim_negs))
            
            # InfoNCE loss: -log(exp(pos/tau) / (exp(pos/tau) + sum(exp(neg/tau))))
            tau = 0.1
            l_pos = np.exp(sim_pos / tau)
            l_negs = np.sum(np.exp(np.array(sim_negs) / tau))
            loss_i = -np.log(l_pos / (l_pos + l_negs + 1e-8))
            infonce_losses.append(loss_i)
            
    mean_pos_sim = np.mean(pos_sims) if len(pos_sims) > 0 else 0.0
    mean_neg_sim = np.mean(neg_sims) if len(neg_sims) > 0 else 0.0
    mean_loss = np.mean(infonce_losses) if len(infonce_losses) > 0 else 0.0
    
    print(f"Fold {f}: Pos Sim = {mean_pos_sim:.4f}, Neg Sim = {mean_neg_sim:.4f}, InfoNCE = {mean_loss:.4f}, Pairs = {len(pos_sims)}")
    results.append({
        "fold": f,
        "n_pairs": len(pos_sims),
        "mean_pos_similarity": mean_pos_sim,
        "mean_neg_similarity": mean_neg_sim,
        "similarity_margin": mean_pos_sim - mean_neg_sim,
        "infonce_loss": mean_loss
    })

res_df = pd.DataFrame(results)
res_df.to_csv("results/stage60/stage60_contrastive_validation.csv", index=False)
print("Saved results/stage60/stage60_contrastive_validation.csv")
