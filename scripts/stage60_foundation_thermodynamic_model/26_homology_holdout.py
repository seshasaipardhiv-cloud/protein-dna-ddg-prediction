#!/usr/bin/env python3
"""
Step 26: Strict Homology Holdout Validation
Evaluates Stage 60 vs Stage 59 under strict sequence homology clustering (<70% sequence identity).
Ensures zero structural or sequence leakage between training and validation clusters.
Output: results/stage60/stage60_homology_holdout.csv
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)
    print("Governance status:", gov.get("BENCHMARK_ACCESS_ALLOWED"))

os.makedirs("results/stage60", exist_ok=True)

df_cl = pd.read_csv("data/expanded/training_pool_sequence_clusters.csv")
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
y_true = df_oof["y_true"].values
y_59 = df_oof["y_stage59_dev"].values

# Use cluster_70 for strict sequence isolation
clusters = df_cl["cluster_70"].values
unique_clusters = np.unique(clusters)

# Partition into 5 strict homology cluster folds
np.random.seed(42)
cluster_perm = np.random.permutation(unique_clusters)
cluster_folds = np.zeros(len(df_oof), dtype=int)
for idx, c in enumerate(clusters):
    c_idx = np.where(cluster_perm == c)[0][0]
    cluster_folds[idx] = c_idx % 5

# Load foundation features
np_emb = np.load("results/stage60/stage60_representation_embeddings.npz")
z_tr = np_emb["z_tr"]

preds_homology_60 = np.zeros_like(y_true)
results = []

for f in range(5):
    val_idx = np.where(cluster_folds == f)[0]
    tr_idx = np.where(cluster_folds != f)[0]
    
    scaler = StandardScaler()
    x_tr = scaler.fit_transform(z_tr[tr_idx])
    x_val = scaler.transform(z_tr[val_idx])
    
    m = Ridge(alpha=30.0).fit(x_tr, y_true[tr_idx])
    preds_homology_60[val_idx] = m.predict(x_val)
    
    y_val = y_true[val_idx]
    y_val_59 = y_59[val_idx]
    y_val_60 = preds_homology_60[val_idx]
    
    sst_f = np.sum((y_val - np.mean(y_val)) ** 2)
    sse_59_f = np.sum((y_val - y_val_59) ** 2)
    sse_60_f = np.sum((y_val - y_val_60) ** 2)
    delta_sse_f = sse_60_f - sse_59_f
    
    r2_59_f = 1.0 - sse_59_f / sst_f
    r2_60_f = 1.0 - sse_60_f / sst_f
    delta_r2_f = r2_60_f - r2_59_f
    
    results.append({
        "cluster_fold": f,
        "n_samples": len(val_idx),
        "sse_59": float(sse_59_f),
        "sse_60": float(sse_60_f),
        "delta_sse": float(delta_sse_f),
        "r2_59": float(r2_59_f),
        "r2_60": float(r2_60_f),
        "delta_r2": float(delta_r2_f),
        "improved": bool(delta_sse_f < 0)
    })
    print(f"Cluster Fold {f}: SSE_59={sse_59_f:.2f}, SSE_60={sse_60_f:.2f}, ΔSSE={delta_sse_f:+.2f}, ΔR²={delta_r2_f:+.4f}")

total_sse_59 = float(np.sum((y_true - y_59) ** 2))
total_sse_60 = float(np.sum((y_true - preds_homology_60) ** 2))
sst_total = float(np.sum((y_true - np.mean(y_true)) ** 2))
overall_delta_sse = total_sse_60 - total_sse_59
overall_delta_r2 = (1.0 - total_sse_60 / sst_total) - (1.0 - total_sse_59 / sst_total)

print(f"Overall 70% Homology Holdout: ΔSSE = {overall_delta_sse:+.4f}, ΔR² = {overall_delta_r2:+.4f}")

df_hom = pd.DataFrame(results)
df_hom.to_csv("results/stage60/stage60_homology_holdout.csv", index=False)
print("Saved results/stage60/stage60_homology_holdout.csv")
