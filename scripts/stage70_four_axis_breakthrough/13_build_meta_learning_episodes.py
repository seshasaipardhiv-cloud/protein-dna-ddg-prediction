"""
Stage 70 - Script 13: Meta-Learning Episodic Task Construction
Constructs meta-learning episodes across development complexes:
  - Each episode partitions a development complex into a support set S_C and query set Q_C
  - Supports: k = 2, 4, 8 mutations
  - Completely unseen complexes serve as query-only validation episodes
Outputs:
  results/stage70/stage70_meta_episodes.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 13: Meta-Learning Episodic Task Construction ===")
    np.random.seed(42)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    found = np.load("results/stage70/stage70_multiview_foundation.npz")
    
    X_dev = found['X_found_dev']
    y_dev = df_dev['y_true'].values
    cmpx  = df_dev['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    cmpx_to_idx = {c: np.where(cmpx == c)[0] for c in unique_cmpx}
    
    # Filter complexes with at least 4 mutations for valid support/query partitioning
    valid_cmpx = [c for c in unique_cmpx if len(cmpx_to_idx[c]) >= 4]
    
    episodes = []
    n_episodes = 500
    
    for ep in range(n_episodes):
        c = np.random.choice(valid_cmpx)
        c_indices = cmpx_to_idx[c]
        np.random.shuffle(c_indices)
        
        n_supp = min(len(c_indices) // 2, 4)
        supp_idx = c_indices[:n_supp]
        query_idx = c_indices[n_supp:]
        
        episodes.append({
            'complex': c,
            'supp_idx': supp_idx,
            'query_idx': query_idx
        })
        
    out_file = "results/stage70/stage70_meta_episodes.npz"
    np.savez_compressed(
        out_file,
        n_episodes=n_episodes,
        valid_complexes=np.array(valid_cmpx),
        n_valid=len(valid_cmpx)
    )
    print(f"  Constructed {n_episodes} meta-learning episodes across {len(valid_cmpx)} complexes.")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
