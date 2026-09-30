"""
Stage 65 - Script 09: Mutation-Family Graph
Constructs a continuous relational graph over mutation operators:
  - Nodes: unique mutation operators (e.g. K->A, R->E, AT->GC)
  - Edges: kernel similarity in chemical transition, charge shift, volume delta, hydropathy shift
  - Graph Laplacian & diffusion operator for smooth information transfer across mutation families

Outputs: results/stage65/stage65_mutation_family_graph.npz
"""
import os
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

def main():
    print("=== Stage 65 - Step 09: Mutation-Family Graph ===")

    mut_npz = np.load("results/stage65/stage65_mutation_operator_space.npz")
    Z_m_dev = mut_npz['Z_m_dev']
    Z_m_bench = mut_npz['Z_m_bench']

    dev_df = pd.read_parquet("results/stage65/stage65_aligned_dev.parquet")
    s64_bench = pd.read_csv("results/stage64/STAGE64_PREDICTIONS.csv")

    dev_ops = (dev_df['wild_type'].astype(str) + "->" + dev_df['mutant'].astype(str)).values
    bench_ops = (s64_bench['wild_type'].astype(str) + "->" + s64_bench['mutant'].astype(str)).values

    unique_ops = sorted(list(set(dev_ops).union(set(bench_ops))))
    n_nodes = len(unique_ops)
    print(f"  Total unique mutation operator nodes: {n_nodes}")

    # Compute centroid representation for each unique mutation operator
    op_vectors = []
    all_ops_list = list(dev_ops) + list(bench_ops)
    all_Z = np.vstack([Z_m_dev, Z_m_bench])

    op_to_idx = {op: i for i, op in enumerate(unique_ops)}
    node_features = np.zeros((n_nodes, all_Z.shape[1]), dtype=np.float32)
    node_counts = np.zeros(n_nodes, dtype=np.float32)

    for i, op in enumerate(all_ops_list):
        idx = op_to_idx[op]
        node_features[idx] += all_Z[i]
        node_counts[idx] += 1.0

    for idx in range(n_nodes):
        if node_counts[idx] > 0:
            node_features[idx] /= node_counts[idx]

    # Compute pairwise RBF kernel similarity matrix
    D = cdist(node_features, node_features, metric='euclidean')
    sigma = float(np.median(D)) + 1e-6
    A = np.exp(- (D**2) / (2.0 * sigma**2)).astype(np.float32)
    np.fill_diagonal(A, 0.0)

    # Normalized Graph Laplacian: L_norm = I - D^(-1/2) A D^(-1/2)
    degrees = np.sum(A, axis=1)
    inv_sqrt_d = 1.0 / np.sqrt(np.maximum(degrees, 1e-6))
    D_mat = np.diag(inv_sqrt_d)
    S = D_mat @ A @ D_mat # Normalized affinity / diffusion matrix

    print(f"  Graph Adjacency Shape: {A.shape}")
    print(f"  Average node degree: {np.mean(degrees):.2f}")
    print(f"  Graph diffusion matrix created with sigma={sigma:.4f}")

    # Map each mutation to its graph node embedding
    dev_node_indices = np.array([op_to_idx[op] for op in dev_ops])
    bench_node_indices = np.array([op_to_idx[op] for op in bench_ops])

    # Message-passed features: S @ node_features
    H_diffused = S @ node_features
    dev_graph_feats = H_diffused[dev_node_indices]
    bench_graph_feats = H_diffused[bench_node_indices]

    os.makedirs("results/stage65", exist_ok=True)
    np.savez_compressed(
        "results/stage65/stage65_mutation_family_graph.npz",
        unique_ops=np.array(unique_ops),
        affinity_matrix=A,
        diffusion_matrix=S,
        dev_graph_feats=dev_graph_feats,
        bench_graph_feats=bench_graph_feats,
        node_features=node_features
    )
    print("  Saved mutation-family graph to results/stage65/stage65_mutation_family_graph.npz")

if __name__ == "__main__":
    main()
