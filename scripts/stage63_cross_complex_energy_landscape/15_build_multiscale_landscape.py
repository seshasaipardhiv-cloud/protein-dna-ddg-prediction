"""
Stage 63 - Script 15: Build Multiscale Landscape
Constructs local (k=8), medium (k=25), and global (k=70) cross-complex landscape representations:
  s_multiscale = w_L * s_L + w_M * s_M + w_G * s_G
with non-negative weights learned via nested cross-validation.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from scipy.optimize import nnls

def main():
    print("=== Stage 63 - Step 15: Build Multiscale Landscape ===")
    
    nodes_df = pd.read_parquet("results/stage63/stage63_mutation_nodes.parquet")
    rank_df = pd.read_csv("results/stage63/stage63_ranking_predictions.csv")
    graph_npz = np.load("results/stage63/stage63_mutation_graph.npz")
    
    A = graph_npz['adjacency_matrix']
    s = rank_df['s_ensemble_rank'].values
    y_true = nodes_df['y_true'].values
    folds = nodes_df['fold'].values
    N = len(s)
    
    # Compute multiscale representations: Local (k=8), Medium (k=25), Global (k=70)
    s_local = np.zeros(N)
    s_medium = np.zeros(N)
    s_global = np.zeros(N)
    
    for i in range(N):
        row = A[i]
        neighbors = np.where(row > 1e-6)[0]
        if len(neighbors) > 0:
            # Sort neighbors by descending weight
            sort_neigh = neighbors[np.argsort(-row[neighbors])]
            # Local: top 8
            k_loc = min(8, len(sort_neigh))
            s_local[i] = np.mean(s[sort_neigh[:k_loc]])
            # Medium: top 25
            k_med = min(25, len(sort_neigh))
            s_medium[i] = np.mean(s[sort_neigh[:k_med]])
            # Global: all available up to 70
            k_glob = min(70, len(sort_neigh))
            s_global[i] = np.mean(s[sort_neigh[:k_glob]])
        else:
            s_local[i] = s[i]
            s_medium[i] = s[i]
            s_global[i] = s[i]
            
    print(f"Individual multiscale correlations with ddG:")
    print(f"  Local  (k=8):  {np.corrcoef(s_local, y_true)[0, 1]:.4f}")
    print(f"  Medium (k=25): {np.corrcoef(s_medium, y_true)[0, 1]:.4f}")
    print(f"  Global (k=70): {np.corrcoef(s_global, y_true)[0, 1]:.4f}")
    
    # Learn combination weights via nested CV
    oof_s_multi = np.zeros(N)
    weights_list = []
    
    for f in sorted(np.unique(folds)):
        tr = np.where(folds != f)[0]
        va = np.where(folds == f)[0]
        
        M_tr = np.column_stack([s_local[tr], s_medium[tr], s_global[tr]])
        M_va = np.column_stack([s_local[va], s_medium[va], s_global[va]])
        
        # Bounded non-negative least squares to targets
        w_f, _ = nnls(M_tr, y_true[tr])
        if np.sum(w_f) > 1e-6:
            w_f = w_f / np.sum(w_f)
        else:
            w_f = np.array([0.4, 0.4, 0.2])
            
        weights_list.append(w_f)
        oof_s_multi[va] = M_va @ w_f
        
    mean_weights = np.mean(weights_list, axis=0)
    print(f"\nOptimal multiscale weights [w_L, w_M, w_G]: {mean_weights}")
    corr_multi = float(np.corrcoef(oof_s_multi, y_true)[0, 1])
    print(f"Combined multiscale correlation with ddG: {corr_multi:.4f}")
    
    out_df = pd.DataFrame({
        'mutation_id': nodes_df['node_id'].values,
        'complex_id': nodes_df['complex_id'].values,
        'mutation': nodes_df['mutation'].values,
        's_local_8': s_local,
        's_medium_25': s_medium,
        's_global_70': s_global,
        's_multiscale': oof_s_multi
    })
    
    out_path = "results/stage63/stage63_multiscale_landscape.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved multiscale landscape to {out_path} ({out_df.shape})")

if __name__ == "__main__":
    main()
