"""
Stage 63 - Script 12: Build Landscape Coordinates
Computes geometric mutation energy landscape coordinates:
local neighborhood centroid L_i, local slope nabla L_i, and local curvature K_i
using cross-complex graph neighbors.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 12: Build Landscape Coordinates ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    graph_npz = np.load("results/stage63/stage63_mutation_graph.npz")
    
    A = graph_npz['adjacency_matrix']
    s = rank_df['s_ensemble_rank'].values
    N = len(s)
    
    # Neighborhood weighted average and median
    L_weighted_mean = A @ s
    
    L_median = np.zeros(N)
    L_curvature = np.zeros(N)
    support_density = np.zeros(N)
    
    for i in range(N):
        row = A[i]
        neighbors = np.where(row > 1e-5)[0]
        if len(neighbors) > 0:
            weights = row[neighbors] / np.sum(row[neighbors])
            s_neigh = s[neighbors]
            # Weighted median
            sort_idx = np.argsort(s_neigh)
            cum_w = np.cumsum(weights[sort_idx])
            med_idx = np.searchsorted(cum_w, 0.5)
            L_median[i] = s_neigh[sort_idx[min(med_idx, len(s_neigh) - 1)]]
            # Local curvature = weighted variance
            L_curvature[i] = np.sum(weights * ((s_neigh - L_weighted_mean[i]) ** 2))
            support_density[i] = np.sum(row > 1e-4)
        else:
            L_median[i] = s[i]
            L_curvature[i] = 0.0
            support_density[i] = 0
            
    # Local slope
    nabla_L = s - L_median
    
    corr_L = np.corrcoef(L_median, nodes_df['y_true'].values)[0, 1]
    print(f"Landscape coordinates computed:")
    print(f"  Local neighborhood median correlation with ddG: {corr_L:.4f}")
    print(f"  Mean local curvature: {np.mean(L_curvature):.4f}")
    print(f"  Mean neighborhood support: {np.mean(support_density):.1f} nodes")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        's_latent': s,
        'L_local_median': L_median,
        'nabla_L_slope': nabla_L,
        'K_local_curvature': L_curvature,
        'support_density': support_density
    })
    
    out_path = "results/stage63/stage63_landscape_coordinates.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved landscape coordinates to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
