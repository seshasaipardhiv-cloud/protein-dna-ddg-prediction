"""
Stage 66 - Script 12: Intra-Complex Mutation Graph Diffusion
Constructs mutation graphs over query mutations belonging to the same complex
and propagates structural transformation messages:
  h_i' = GNN(h_i, {h_k, e_{ik}})
Outputs: results/stage66/stage66_complex_graphs.npz
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

def diffuse_complex_graph(df, X):
    complex_ids = df['complex_id'].values
    unique_cmpx = np.unique(complex_ids)

    out = np.zeros_like(X)

    for c in unique_cmpx:
        idx = np.where(complex_ids == c)[0]
        n_c = len(idx)
        if n_c == 1:
            out[idx] = X[idx]
            continue

        X_c = X[idx]
        # Affinity matrix based on feature similarity + identity
        norm_X = np.linalg.norm(X_c, axis=1, keepdims=True) + 1e-8
        sim = (X_c @ X_c.T) / (norm_X @ norm_X.T)
        A = np.maximum(0, sim)
        np.fill_diagonal(A, 1.0)

        # Symmetric normalization: D^{-1/2} A D^{-1/2}
        D = np.diag(1.0 / np.sqrt(np.sum(A, axis=1) + 1e-8))
        A_norm = D @ A @ D

        # 2-step graph message passing
        H1 = A_norm @ X_c
        H2 = A_norm @ H1

        out[idx] = 0.5 * X_c + 0.3 * H1 + 0.2 * H2

    return out

def main():
    print("=== Stage 66 - Step 12: Intra-Complex Mutation Graph Diffusion ===")

    dev_df   = pd.read_parquet("results/stage66/stage66_aligned_dev.parquet")
    bench_df = pd.read_csv("results/stage65/STAGE65_PREDICTIONS.csv")

    align_npz = np.load("results/stage66/stage66_aligned_representations.npz")
    z_dev = align_npz['z_univ_dev']
    z_b   = align_npz['z_univ_bench']

    g_dev = diffuse_complex_graph(dev_df, z_dev)
    g_b   = diffuse_complex_graph(bench_df, z_b)

    scaler = StandardScaler()
    g_dev_s = scaler.fit_transform(g_dev)
    g_b_s   = scaler.transform(g_b)

    print(f"  Intra-Complex Graph diffusion features: Dev {g_dev_s.shape}, Bench {g_b_s.shape}")

    out_path = "results/stage66/stage66_complex_graphs.npz"
    np.savez_compressed(
        out_path,
        g_dev=g_dev_s,
        g_bench=g_b_s
    )
    print(f"  Saved intra-complex graph features to {out_path}")

if __name__ == "__main__":
    main()
