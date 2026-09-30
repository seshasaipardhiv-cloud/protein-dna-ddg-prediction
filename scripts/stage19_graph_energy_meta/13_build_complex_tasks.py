"""
Stage 19 - Step 13: Build Complex-as-Task Meta-Learning Tasks
============================================================
Per Stage 19 Sections 16, 17, 19:
Constructs meta-learning tasks across training complexes (N=42):
  - Each complex with >= 2 mutations is partitioned into Support and Query sets.
  - Zero-shot guarantee: NEVER includes benchmark mutations in support sets.
  - Saves task definitions for training meta-learners.
"""

import os
import sys
import json
import numpy as np
import pandas as pd

def main():
    print("=" * 80)
    print("STAGE 19 - STEP 13: BUILD COMPLEX META-LEARNING TASKS")
    print("=" * 80)

    df_train = pd.read_parquet("data/stage19/stage19_train_pool.parquet")
    pdb_col = 'pdb_id' if 'pdb_id' in df_train.columns else 'PDB'
    
    unique_pdbs = df_train[pdb_col].unique()
    tasks = []

    np.random.seed(42)
    for pdb in unique_pdbs:
        idx = np.where(df_train[pdb_col] == pdb)[0]
        n_muts = len(idx)
        if n_muts >= 2:
            # Shuffle indices
            perm = np.random.permutation(idx)
            # Partition: support (approx 30-50% or min 1)
            n_supp = max(1, int(n_muts * 0.4))
            supp_idx = perm[:n_supp].tolist()
            query_idx = perm[n_supp:].tolist()
            tasks.append({
                "pdb_id": str(pdb),
                "total_mutations": n_muts,
                "support_indices": supp_idx,
                "query_indices": query_idx
            })

    print(f"Constructed {len(tasks)} meta-learning tasks from {len(unique_pdbs)} training complexes.")
    print(f"Mean mutations per task: {np.mean([t['total_mutations'] for t in tasks]):.1f}")

    out_path = "data/stage19/meta_tasks_train.json"
    with open(out_path, "w") as f:
        json.dump(tasks, f, indent=2)

    summary = {
        "n_tasks": len(tasks),
        "total_training_complexes": len(unique_pdbs),
        "mean_support_size": float(np.mean([len(t['support_indices']) for t in tasks])),
        "mean_query_size": float(np.mean([len(t['query_indices']) for t in tasks])),
        "status": "TASKS_CONSTRUCTED"
    }

    sum_path = "results/stage19/meta_tasks_summary.json"
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Tasks saved to {out_path}. Summary: {sum_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
