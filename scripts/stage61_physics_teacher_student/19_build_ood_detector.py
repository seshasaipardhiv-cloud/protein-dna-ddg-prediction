#!/usr/bin/env python3
"""
Step 19: Build Multi-Space Out-Of-Distribution (OOD) Detector
Computes independent domain-shift metrics:
1. D_phys: distance to development centroid in physics-teacher space
2. D_struct: distance to development centroid in structural interface space
3. D_OOD: composite normalized OOD score in [0, 1]
4. Agreement filter: detects ambiguity between physics and structural distances
Outputs: results/stage61/stage61_ood_scores.csv
         results/stage61/stage61_ood_summary.json
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

os.makedirs("results/stage61", exist_ok=True)

# 1. Physics space representations
np_teach = np.load("results/stage61/stage61_teacher_embeddings.npz")
z_phys_tr = np_teach["z_physics_tr"] # (1180, 64)
z_phys_bm = np_teach["z_physics_bm"] # (976, 64)

# 2. Structural space representations
df_tr_pda = pd.read_parquet("results/stage42/pda_features_train_clean.parquet")
df_bm_pda = pd.read_parquet("results/stage42/pda_features_bench.parquet")

struct_cols = ["total_contacts", "contact_density", "min_dna_distance", "rsa_complex", "delta_sasa", "delta_interface_contacts"]
s_struct = StandardScaler()
X_str_tr = s_struct.fit_transform(df_tr_pda[struct_cols].values)
X_str_bm = s_struct.transform(df_bm_pda[struct_cols].values)

# Compute centroids and covariances on training set
mu_phys = np.mean(z_phys_tr, axis=0)
d_phys_tr = np.linalg.norm(z_phys_tr - mu_phys, axis=1)
d_phys_bm = np.linalg.norm(z_phys_bm - mu_phys, axis=1)

mu_str = np.mean(X_str_tr, axis=0)
d_str_tr = np.linalg.norm(X_str_tr - mu_str, axis=1)
d_str_bm = np.linalg.norm(X_str_bm - mu_str, axis=1)

# Normalize distances using training percentiles
p95_phys = np.percentile(d_phys_tr, 95)
p95_str = np.percentile(d_str_tr, 95)

norm_d_phys_tr = d_phys_tr / p95_phys
norm_d_phys_bm = d_phys_bm / p95_phys

norm_d_str_tr = d_str_tr / p95_str
norm_d_str_bm = d_str_bm / p95_str

# Composite OOD score: mean of normalized physics & structural distances
ood_tr = 0.5 * norm_d_phys_tr + 0.5 * norm_d_str_tr
ood_bm = 0.5 * norm_d_phys_bm + 0.5 * norm_d_str_bm

# Disagreement / Ambiguity test: if one space is low (<0.8) and other is high (>1.2)
ambig_tr = (norm_d_phys_tr > 1.2) ^ (norm_d_str_tr > 1.2)
ambig_bm = (norm_d_phys_bm > 1.2) ^ (norm_d_str_bm > 1.2)

# High OOD flag (composite score > 1.0)
high_ood_tr = (ood_tr > 1.0)
high_ood_bm = (ood_bm > 1.0)

print(f"OOD Audit: Dev Mean OOD = {np.mean(ood_tr):.4f} (High OOD: {np.mean(high_ood_tr)*100:.1f}%)")
print(f"OOD Audit: Bench Mean OOD = {np.mean(ood_bm):.4f} (High OOD: {np.mean(high_ood_bm)*100:.1f}%)")

# Save combined dataframe
df_oof = pd.read_csv("results/stage60/stage60_oof_predictions.csv")
df_bm59 = pd.read_csv("results/stage59/STAGE59_PREDICTIONS.csv")

df_ood_tr = pd.DataFrame({
    "mutation_id": df_oof["mutation_id"],
    "dataset": "dev",
    "d_phys": d_phys_tr,
    "d_struct": d_str_tr,
    "norm_d_phys": norm_d_phys_tr,
    "norm_d_struct": norm_d_str_tr,
    "ood_score": ood_tr,
    "is_ambiguous": ambig_tr.astype(int),
    "is_high_ood": high_ood_tr.astype(int)
})

df_ood_bm = pd.DataFrame({
    "mutation_id": df_bm59["mutation_id"],
    "dataset": "bench",
    "d_phys": d_phys_bm,
    "d_struct": d_str_bm,
    "norm_d_phys": norm_d_phys_bm,
    "norm_d_struct": norm_d_str_bm,
    "ood_score": ood_bm,
    "is_ambiguous": ambig_bm.astype(int),
    "is_high_ood": high_ood_bm.astype(int)
})

df_all_ood = pd.concat([df_ood_tr, df_ood_bm], ignore_index=True)
df_all_ood.to_csv("results/stage61/stage61_ood_scores.csv", index=False)

summary = {
    "dev_mean_ood": float(np.mean(ood_tr)),
    "dev_high_ood_pct": float(np.mean(high_ood_tr) * 100.0),
    "bench_mean_ood": float(np.mean(ood_bm)),
    "bench_high_ood_pct": float(np.mean(high_ood_bm) * 100.0),
    "bench_mean_phys_distance": float(np.mean(norm_d_phys_bm)),
    "bench_mean_struct_distance": float(np.mean(norm_d_str_bm))
}

with open("results/stage61/stage61_ood_summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("Saved results/stage61/stage61_ood_scores.csv and stage61_ood_summary.json")
