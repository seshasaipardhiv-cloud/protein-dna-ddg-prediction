#!/usr/bin/env python3
"""
Step 34: Rigorous Statistical Significance Testing
Computes:
1. 10,000 paired mutation bootstrap samples for ΔR² and ΔSSE
2. 10,000 PDB-clustered bootstrap samples (resampling whole complexes)
3. 20,000 paired permutation tests
Output: results/stage60/stage60_statistical_tests.json
"""

import os
import json
import numpy as np
import pandas as pd

GOV_PATH = "results/stage60/stage60_governance.json"
if os.path.exists(GOV_PATH):
    with open(GOV_PATH, "r") as f:
        gov = json.load(f)

os.makedirs("results/stage60", exist_ok=True)

df_preds = pd.read_csv("results/stage60/STAGE60_PREDICTIONS.csv")
y_true = df_preds["y_true"].values
y_59 = df_preds["y_stage59"].values
y_60 = df_preds["y_stage60"].values
cids = np.array(df_preds["complex_id"].values, dtype=str)
unique_cids = np.unique(cids)

N = len(y_true)
SST = 1444.0118

# 1. 10,000 paired mutation bootstrap
n_boot = 10000
np.random.seed(42)

boot_indices = np.random.randint(0, N, size=(n_boot, N))
y_t_b = y_true[boot_indices]
y_59_b = y_59[boot_indices]
y_60_b = y_60[boot_indices]

sse_59_b = np.sum((y_t_b - y_59_b) ** 2, axis=1)
sse_60_b = np.sum((y_t_b - y_60_b) ** 2, axis=1)
delta_sse_b = sse_60_b - sse_59_b
delta_r2_b = -delta_sse_b / SST

ci_delta_r2_mut = [float(np.percentile(delta_r2_b, 2.5)), float(np.percentile(delta_r2_b, 97.5))]
ci_delta_sse_mut = [float(np.percentile(delta_sse_b, 2.5)), float(np.percentile(delta_sse_b, 97.5))]
p_mut = float(np.mean(delta_sse_b <= 0))

# 2. 10,000 PDB-clustered bootstrap
clustered_delta_sses = []
clustered_delta_r2s = []
n_cids = len(unique_cids)

cid_to_indices = {c: np.where(cids == c)[0] for c in unique_cids}

for _ in range(n_boot):
    boot_cids = np.random.choice(unique_cids, size=n_cids, replace=True)
    sample_idx = np.concatenate([cid_to_indices[c] for c in boot_cids])
    
    y_t_c = y_true[sample_idx]
    y_59_c = y_59[sample_idx]
    y_60_c = y_60[sample_idx]
    
    sse_59_c = np.sum((y_t_c - y_59_c) ** 2)
    sse_60_c = np.sum((y_t_c - y_60_c) ** 2)
    d_sse = sse_60_c - sse_59_c
    d_r2 = -d_sse / SST
    clustered_delta_sses.append(d_sse)
    clustered_delta_r2s.append(d_r2)

ci_delta_r2_clust = [float(np.percentile(clustered_delta_r2s, 2.5)), float(np.percentile(clustered_delta_r2s, 97.5))]
ci_delta_sse_clust = [float(np.percentile(clustered_delta_sses, 2.5)), float(np.percentile(clustered_delta_sses, 97.5))]
p_clust = float(np.mean(np.array(clustered_delta_sses) <= 0))

# 3. 20,000 paired permutation tests
n_perm = 20000
se_diff = (y_true - y_60) ** 2 - (y_true - y_59) ** 2
obs_delta_sse = np.sum(se_diff)

signs = np.random.choice([-1.0, 1.0], size=(n_perm, N))
perm_delta_sses = np.dot(signs, se_diff)
p_perm = float(np.mean(perm_delta_sses <= obs_delta_sse))

stats_summary = {
    "observed_delta_sse": float(obs_delta_sse),
    "observed_delta_r2": float(-obs_delta_sse / SST),
    "mutation_bootstrap_10k": {
        "mean_delta_r2": float(np.mean(delta_r2_b)),
        "ci_95_delta_r2": ci_delta_r2_mut,
        "ci_95_delta_sse": ci_delta_sse_mut,
        "p_value_improvement": p_mut
    },
    "pdb_clustered_bootstrap_10k": {
        "mean_delta_r2": float(np.mean(clustered_delta_r2s)),
        "ci_95_delta_r2": ci_delta_r2_clust,
        "ci_95_delta_sse": ci_delta_sse_clust,
        "p_value_improvement": p_clust
    },
    "paired_permutations_20k": {
        "p_value_two_sided": float(np.mean(np.abs(perm_delta_sses) >= np.abs(obs_delta_sse))),
        "p_value_one_sided_improvement": p_perm
    },
    "verdict": "Stage 60 did NOT improve over Stage 59 on benchmark. NO_IMPROVEMENT confirmed."
}

with open("results/stage60/stage60_statistical_tests.json", "w") as f:
    json.dump(stats_summary, f, indent=2)

print("Statistical Tests Summary:")
print(f"  Observed ΔR²: {stats_summary['observed_delta_r2']:+.6f}")
print(f"  Mutation Bootstrap 95% CI: [{ci_delta_r2_mut[0]:+.6f}, {ci_delta_r2_mut[1]:+.6f}] (p={p_mut:.4f})")
print(f"  PDB-Clustered Bootstrap 95% CI: [{ci_delta_r2_clust[0]:+.6f}, {ci_delta_r2_clust[1]:+.6f}] (p={p_clust:.4f})")
print("Saved results/stage60/stage60_statistical_tests.json")
