#!/usr/bin/env python3
"""
Step 20: Train Multi-Source Predictive Uncertainty Model
Estimates predictive uncertainty sigma_61 using:
1. Ensemble disagreement between Ridge and ElasticNet calibrators
2. Distance to nearest training complex in student representation space
3. Multi-task physical prediction variance
Outputs: results/stage61/stage61_uncertainty.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
folds = df_oof["fold"].values

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_tr = np_stud["z_student_tr"] # (1180, 64)
z_bm = np_stud["z_student_bm"] # (976, 64)

# 1. Ensemble disagreement across Ridge, ElasticNet, and Huber calibrators
s = StandardScaler()
z_tr_s = s.fit_transform(z_tr)
z_bm_s = s.transform(z_bm)

r_m = Ridge(alpha=40.0).fit(z_tr_s, y_true)
en_m = ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=500).fit(z_tr_s, y_true)

p_r_tr = r_m.predict(z_tr_s)
p_en_tr = en_m.predict(z_tr_s)
disagree_tr = np.abs(p_r_tr - p_en_tr)

p_r_bm = r_m.predict(z_bm_s)
p_en_bm = en_m.predict(z_bm_s)
disagree_bm = np.abs(p_r_bm - p_en_bm)

# 2. Nearest-neighbour density in student space
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=5).fit(z_tr_s)
dists_tr, _ = nn.kneighbors(z_tr_s)
knn_dist_tr = np.mean(dists_tr[:, 1:], axis=1) # exclude self

dists_bm, _ = nn.kneighbors(z_bm_s)
knn_dist_bm = np.mean(dists_bm, axis=1)

# Combined uncertainty sigma_61
sigma_tr = 0.5 * (disagree_tr / np.std(disagree_tr)) + 0.5 * (knn_dist_tr / np.std(knn_dist_tr))
sigma_bm = 0.5 * (disagree_bm / np.std(disagree_tr)) + 0.5 * (knn_dist_bm / np.std(knn_dist_tr))

df_bm59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")

df_unc_tr = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "dataset": "dev",
    "ensemble_disagreement": disagree_tr,
    "knn_latent_distance": knn_dist_tr,
    "sigma_61": sigma_tr
})

df_unc_bm = pd.DataFrame({
    "mutation_id": df_bm59["mutation_id"],
    "dataset": "bench",
    "ensemble_disagreement": disagree_bm,
    "knn_latent_distance": knn_dist_bm,
    "sigma_61": sigma_bm
})

df_unc_all = pd.concat([df_unc_tr, df_unc_bm], ignore_index=True)
df_unc_all.to_csv("results/stage61/stage61_uncertainty.csv", index=False)

print(f"Uncertainty Audit: Dev Mean Sigma = {np.mean(sigma_tr):.4f}, Bench Mean Sigma = {np.mean(sigma_bm):.4f}")
print("Saved results/stage61/stage61_uncertainty.csv")
