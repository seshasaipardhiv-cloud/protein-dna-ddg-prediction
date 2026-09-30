"""
Stage 64 - Script 09: Build Mutation-Operator x Environment Matrix
Constructs sparse matrix M_{g,e} where:
  g = mutation operator (e.g. K->A, R->E, AT->GC)
  e = interface-environment cluster (0 .. K-1)

Applies Empirical-Bayes shrinkage to sparse cells.
Outputs: results/stage64/stage64_mutation_operator_matrix.csv
"""
import os
import numpy as np
import pandas as pd

def main():
    print("=== Stage 64 - Step 09: Build Mutation-Operator x Environment Matrix ===")

    # Load data
    prot_df = pd.read_parquet("results/stage64/stage64_protein_train.parquet")
    cl_data = np.load("results/stage64/stage64_cluster_centers.npz")
    tr_clusters = cl_data['train_clusters']
    selected_k  = int(cl_data['selected_k'])

    prot_df['env_cluster'] = tr_clusters
    prot_df['mut_op'] = prot_df['wild_type'].astype(str) + "->" + prot_df['mutant'].astype(str)
    if 'target' not in prot_df.columns:
        prot_df['target'] = prot_df['y_true']

    # Global prior for empirical Bayes shrinkage
    global_mean = float(prot_df['target'].mean())
    prior_weight = 5.0 # shrinkage hyperparameter lambda

    # Group by (mut_op, env_cluster)
    grouped = prot_df.groupby(['mut_op', 'env_cluster'])['target'].agg(['count', 'mean', 'std']).reset_index()

    # Empirical Bayes shrinkage: y_shrunk = (count * mean + lambda * global_mean) / (count + lambda)
    grouped['shrunk_ddg'] = (grouped['count'] * grouped['mean'] + prior_weight * global_mean) / (grouped['count'] + prior_weight)

    # Pivot to matrix form M_{g,e}
    matrix_pivot = grouped.pivot(index='mut_op', columns='env_cluster', values='shrunk_ddg')
    count_pivot  = grouped.pivot(index='mut_op', columns='env_cluster', values='count').fillna(0)

    # Save tidy format and matrix format
    out_tidy = "results/stage64/stage64_mutation_operator_matrix.csv"
    grouped.to_csv(out_tidy, index=False)
    print(f"  Mutation-operator pairs observed: {len(grouped)}")
    print(f"  Unique mutation operators: {prot_df['mut_op'].nunique()}")
    print(f"  Environment clusters: {selected_k}")
    print(f"  Saved tidy matrix to {out_tidy}")

    # Also save npz with dense / sparse representations
    all_ops = sorted(prot_df['mut_op'].unique())
    M = np.full((len(all_ops), selected_k), np.nan, dtype=np.float32)
    W = np.zeros((len(all_ops), selected_k), dtype=np.float32)

    op_to_idx = {op: i for i, op in enumerate(all_ops)}
    for _, row in grouped.iterrows():
        i = op_to_idx[row['mut_op']]
        j = int(row['env_cluster'])
        M[i, j] = row['shrunk_ddg']
        W[i, j] = row['count']

    np.savez_compressed(
        "results/stage64/stage64_mutation_operator_arrays.npz",
        M=M, W=W, all_ops=np.array(all_ops),
        global_mean=global_mean, prior_weight=prior_weight
    )
    print(f"  Saved array representation to results/stage64/stage64_mutation_operator_arrays.npz")

if __name__ == "__main__":
    main()
