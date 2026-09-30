#!/usr/bin/env python3
"""
Step 09: Contrastive Physics Pretraining Validation
Evaluates cross-complex contrastive alignment in physics embedding space:
- Positive pairs: identical or similar physical transformation in DIFFERENT PDB complexes
- Negative pairs: opposite transformations or dissimilar physical responses
Measures InfoNCE loss, positive similarity, and negative similarity across 5 PDB folds.
Output: results/stage61/stage61_contrastive_validation.csv
"""

import os
import json
import numpy as np
import pandas as pd

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys = np_teach["z_physics_tr"] # (1180, 64)

z_norm = z_phys / np.maximum(np.linalg.norm(z_phys, axis=1, keepdims=True), 1e-8)

cids = np.array(df_oof["complex_id"].values, dtype=str)
folds = df_oof["fold"].values
wt_arr = np.array(df_oof["wild_type"].values, dtype=str)
mut_arr = np.array(df_oof["mutant"].values, dtype=str)
trans_arr = np.array([f"{w}->{m}" for w, m in zip(wt_arr, mut_arr)])

results = []
np.random.seed(42)

for f in range(5):
    val_idx = np.where(folds == f)[0]
    
    pos_sims = []
    neg_sims = []
    infonce_losses = []
    
    for i in val_idx:
        c_i = cids[i]
        t_i = trans_arr[i]
        
        pos_candidates = [j for j in val_idx if cids[j] != c_i and trans_arr[j] == t_i]
        neg_candidates = [j for j in val_idx if cids[j] != c_i and trans_arr[j] != t_i]
        
        if len(pos_candidates) > 0 and len(neg_candidates) >= 5:
            p_j = np.random.choice(pos_candidates)
            sim_pos = float(np.dot(z_norm[i], z_norm[p_j]))
            pos_sims.append(sim_pos)
            
            negs = np.random.choice(neg_candidates, size=min(10, len(neg_candidates)), replace=False)
            sim_negs = [float(np.dot(z_norm[i], z_norm[n])) for n in negs]
            neg_sims.append(np.mean(sim_negs))
            
            tau = 0.1
            l_pos = np.exp(sim_pos / tau)
            l_negs = np.sum(np.exp(np.array(sim_negs) / tau))
            loss_i = -np.log(l_pos / (l_pos + l_negs + 1e-8))
            infonce_losses.append(loss_i)
            
    mean_pos = float(np.mean(pos_sims)) if len(pos_sims) > 0 else 0.0
    mean_neg = float(np.mean(neg_sims)) if len(neg_sims) > 0 else 0.0
    mean_loss = float(np.mean(infonce_losses)) if len(infonce_losses) > 0 else 0.0
    
    print(f"Fold {f}: Pos Sim = {mean_pos:.4f}, Neg Sim = {mean_neg:.4f}, Margin = {mean_pos - mean_neg:+.4f}, InfoNCE = {mean_loss:.4f}")
    results.append({
        "fold": f,
        "n_pairs": len(pos_sims),
        "mean_pos_similarity": mean_pos,
        "mean_neg_similarity": mean_neg,
        "similarity_margin": mean_pos - mean_neg,
        "infonce_loss": mean_loss
    })

res_df = pd.DataFrame(results)
res_df.to_csv("results/stage61/stage61_contrastive_validation.csv", index=False)
print("Saved results/stage61/stage61_contrastive_validation.csv")
