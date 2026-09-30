#!/usr/bin/env python3
"""
Step 25: Strict Homology Holdout Validation
Evaluates Stage 61 vs Stage 59 across 5 sequence homology folds (<70% sequence identity isolation).
Output: results/stage61/stage61_homology_holdout.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

df_cl = pd.read_csv("data/expanded/training_pool_sequence_clusters.csv")
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values

clusters = df_cl["cluster_70"].values
unique_clusters = np.unique(clusters)

np.random.seed(42)
cluster_perm = np.random.permutation(unique_clusters)
cluster_folds = np.zeros(len(df_oof), dtype=int)
for idx, c in enumerate(clusters):
    c_idx = np.where(cluster_perm == c)[0][0]
    cluster_folds[idx] = c_idx % 5

np_stud = np.load("results/stage61/stage61_student_embeddings.npz")
z_tr = np_stud["z_student_tr"]

preds_homology_61 = np.zeros_like(y_true)
results = []

for f in range(5):
    val_idx = np.where(cluster_folds == f)[0]
    tr_idx = np.where(cluster_folds != f)[0]
    
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_tr[tr_idx])
    x_val = scaler.transform(z_tr[val_idx])
    
    m = ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=500).fit(x_tr, y_true[tr_idx])
    preds_homology_61[val_idx] = m.predict(x_val)
    
    y_val = y_true[val_idx]
    y_v_59 = y_59[val_idx]
    y_v_61 = preds_homology_61[val_idx]
    
    sst_f = np.sum((y_val - np.mean(y_val)) ** 2)
    sse_59_f = np.sum((y_val - y_v_59) ** 2)
    sse_61_f = np.sum((y_val - y_v_61) ** 2)
    delta_sse_f = sse_61_f - sse_59_f
    
    r2_59_f = 1.0 - sse_59_f / sst_f
    r2_61_f = 1.0 - sse_61_f / sst_f
    delta_r2_f = r2_61_f - r2_59_f
    
    results.append({
        "cluster_fold": f,
        "n_samples": len(val_idx),
        "sse_59": float(sse_59_f),
        "sse_61": float(sse_61_f),
        "delta_sse": float(delta_sse_f),
        "r2_59": float(r2_59_f),
        "r2_61": float(r2_61_f),
        "delta_r2": float(delta_r2_f),
        "improved": bool(delta_sse_f < 0)
    })
    print(f"Cluster Fold {f}: SSE_59 = {sse_59_f:.2f}, SSE_61 = {sse_61_f:.2f}, ΔSSE = {delta_sse_f:+.2f}, ΔR² = {delta_r2_f:+.4f}")

total_sse_59 = float(np.sum((y_true - y_59) ** 2))
total_sse_61 = float(np.sum((y_true - preds_homology_61) ** 2))
sst_total = float(np.sum((y_true - np.mean(y_true)) ** 2))
overall_delta_sse = total_sse_61 - total_sse_59
overall_delta_r2 = (1.0 - total_sse_61 / sst_total) - (1.0 - total_sse_59 / sst_total)

print(f"Overall 70% Homology Holdout: ΔSSE = {overall_delta_sse:+.4f}, ΔR² = {overall_delta_r2:+.4f}")

df_hom = pd.DataFrame(results)
df_hom.to_csv("results/stage61/stage61_homology_holdout.csv", index=False)
print("Saved results/stage61/stage61_homology_holdout.csv")
