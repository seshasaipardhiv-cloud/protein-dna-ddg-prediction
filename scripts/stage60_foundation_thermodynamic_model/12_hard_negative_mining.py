#!/usr/bin/env python3
"""
Step 12: Hard Negative Mining
Constructs three classes of hard negative pairs for each mutation:
1. Type I: Same WT environment, different mutation transformation
2. Type II: Same mutation transformation, different structural environment
3. Type III: Similar structural environment, opposite biochemical transformation
Computes cosine margin and discrimination metrics.
Output: results/stage60/stage60_hard_negatives.json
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

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"]
z_norm = z_tr / np.maximum(np.linalg.norm(z_tr, axis=1, keepdims=True), 1e-8)

cids = np.array(df_oof["complex_id"].values, dtype=str)
wt_arr = np.array(df_oof["wild_type"].values, dtype=str)
mut_arr = np.array(df_oof["mutant"].values, dtype=str)
trans_arr = np.array([f"{w}->{m}" for w, m in zip(wt_arr, mut_arr)])

# Pair mining
n_samples = len(df_oof)
type1_sims = []
type2_sims = []
type3_sims = []

for i in range(n_samples):
    c_i = cids[i]
    w_i = wt_arr[i]
    m_i = mut_arr[i]
    t_i = trans_arr[i]
    
    # Type I: Same complex & WT, different mutant
    t1_candidates = [j for j in range(n_samples) if cids[j] == c_i and wt_arr[j] == w_i and mut_arr[j] != m_i]
    if t1_candidates:
        j_sel = np.random.choice(t1_candidates)
        type1_sims.append(float(np.dot(z_norm[i], z_norm[j_sel])))
        
    # Type II: Same mutation, different complex
    t2_candidates = [j for j in range(n_samples) if cids[j] != c_i and trans_arr[j] == t_i]
    if t2_candidates:
        j_sel = np.random.choice(t2_candidates)
        type2_sims.append(float(np.dot(z_norm[i], z_norm[j_sel])))
        
    # Type III: Reverse / opposite transformation (m -> w)
    t3_candidates = [j for j in range(n_samples) if wt_arr[j] == m_i and mut_arr[j] == w_i]
    if t3_candidates:
        j_sel = np.random.choice(t3_candidates)
        type3_sims.append(float(np.dot(z_norm[i], z_norm[j_sel])))

stats = {
    "num_samples": n_samples,
    "type1_same_env_diff_mut_count": len(type1_sims),
    "type1_mean_similarity": float(np.mean(type1_sims)) if type1_sims else 0.0,
    "type2_same_mut_diff_env_count": len(type2_sims),
    "type2_mean_similarity": float(np.mean(type2_sims)) if type2_sims else 0.0,
    "type3_opposite_transformation_count": len(type3_sims),
    "type3_mean_similarity": float(np.mean(type3_sims)) if type3_sims else 0.0,
    "hard_negative_discrimination_margin": float(np.mean(type2_sims) - np.mean(type1_sims)) if (type2_sims and type1_sims) else 0.0
}

print("Hard Negative Mining Results:")
for k, v in stats.items():
    print(f"  {k}: {v}")

with open("results/stage60/stage60_hard_negatives.json", "w") as f:
    json.dump(stats, f, indent=2)

print("Saved results/stage60/stage60_hard_negatives.json")
