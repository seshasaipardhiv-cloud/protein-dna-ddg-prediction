"""
Stage 63 - Script 13: Graph Diffusion
Diffuses latent energy landscape coordinates across cross-complex edges:
  S^(t+1) = alpha * A * S^(t) + (1 - alpha) * S_0
evaluating alpha in [0.05, 0.10, 0.20, 0.30, 0.50] to prevent oversmoothing.
"""

import os
import pandas as pd
import numpy as np

def main():
    print("=== Stage 63 - Step 13: Graph Diffusion ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    graph_npz = np.load("results/stage63/stage63_mutation_graph.npz")
    
    A = graph_npz['adjacency_matrix']
    S0 = rank_df['s_ensemble_rank'].values
    y_true = nodes_df['y_true'].values
    
    alpha_grid = [0.05, 0.10, 0.20, 0.30, 0.50]
    diffusion_results = {}
    best_corr = -1.0
    best_alpha = None
    best_S_diffused = None
    
    for alpha in alpha_grid:
        S_t = S0.copy()
        for step in range(5):
            S_t = alpha * (A @ S_t) + (1.0 - alpha) * S0
            
        corr = float(np.corrcoef(S_t, y_true)[0, 1])
        diffusion_results[alpha] = S_t
        print(f"  alpha = {alpha:4.2f} (5 steps): correlation with ddG = {corr:.4f}")
        
        if corr > best_corr:
            best_corr = corr
            best_alpha = alpha
            best_S_diffused = S_t.copy()
            
    print(f"Optimal diffusion rate: alpha = {best_alpha:.2f} (correlation = {best_corr:.4f})")
    
    # Save graph diffusion table
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        'S0_initial': S0,
        'S_diffused_opt': best_S_diffused,
        'S_diffused_005': diffusion_results[0.05],
        'S_diffused_010': diffusion_results[0.10],
        'S_diffused_020': diffusion_results[0.20],
        'S_diffused_050': diffusion_results[0.50]
    })
    
    out_path = "results/stage63/stage63_graph_diffusion.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved graph diffusion results to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
