#!/usr/bin/env python3
"""
Step 13: Build Complex Meta-Tasks
Groups training mutations by PDB complex to construct episodic meta-tasks:
For each complex c with >= 2 mutations:
- Support mutations (50% or min 1)
- Query mutations (remaining)
Outputs task definitions to results/stage60/stage60_complex_meta_tasks.json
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
cids = np.array(df_oof["complex_id"].values, dtype=str)
unique_cids = np.unique(cids)

np.random.seed(42)

meta_tasks = {}
multi_mut_complexes = []
single_mut_complexes = []

for cid in unique_cids:
    idx = np.where(cids == cid)[0]
    n_mut = len(idx)
    if n_mut >= 2:
        perm = np.random.permutation(idx)
        n_supp = max(1, n_mut // 2)
        supp_idx = perm[:n_supp].tolist()
        query_idx = perm[n_supp:].tolist()
        meta_tasks[cid] = {
            "n_total": n_mut,
            "support_indices": supp_idx,
            "query_indices": query_idx
        }
        multi_mut_complexes.append(cid)
    else:
        single_mut_complexes.append(cid)
        meta_tasks[cid] = {
            "n_total": n_mut,
            "support_indices": idx.tolist(),
            "query_indices": idx.tolist()
        }

task_summary = {
    "num_complexes": len(unique_cids),
    "multi_mutation_complexes": len(multi_mut_complexes),
    "single_mutation_complexes": len(single_mut_complexes),
    "total_mutations": len(df_oof),
    "meta_tasks": meta_tasks
}

print(f"Constructed meta-tasks across {len(unique_cids)} complexes: {len(multi_mut_complexes)} multi-mutation, {len(single_mut_complexes)} single-mutation")

with open("results/stage60/stage60_complex_meta_tasks.json", "w") as f:
    json.dump(task_summary, f, indent=2)

print("Saved results/stage60/stage60_complex_meta_tasks.json")
