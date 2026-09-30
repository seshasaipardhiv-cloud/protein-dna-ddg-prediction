"""
Stage 70 - Script 18: Pairwise Landscape Construction
Constructs pairwise mutation comparisons within comparable structural environments:
  - Pairs (i, j) within same complex or structural regime
  - Pairwise relative energy target Delta_y = y_i - y_j
  - Direction classification target: sign(y_i - y_j)
Outputs:
  results/stage70/stage70_pairwise_landscape.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 18: Pairwise Landscape Construction ===")
    np.random.seed(42)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    pre = np.load("results/stage70/stage70_pretrained_foundation.npz")
    
    Z_dev = pre['Z_dev']
    y_dev = df_dev['y_true'].values
    cmpx  = df_dev['complex_id'].values
    
    unique_cmpx = np.unique(cmpx)
    pair_i = []
    pair_j = []
    delta_y = []
    
    for c in unique_cmpx:
        idx_c = np.where(cmpx == c)[0]
        if len(idx_c) < 2: continue
        
        # Form all pairs within same complex
        for a in range(len(idx_c)):
            for b in range(a + 1, len(idx_c)):
                i, j = idx_c[a], idx_c[b]
                pair_i.append(i)
                pair_j.append(j)
                delta_y.append(y_dev[i] - y_dev[j])
                
    pair_i = np.array(pair_i)
    pair_j = np.array(pair_j)
    delta_y = np.array(delta_y, dtype=np.float32)
    
    out_file = "results/stage70/stage70_pairwise_landscape.npz"
    np.savez_compressed(
        out_file,
        pair_i=pair_i,
        pair_j=pair_j,
        delta_y=delta_y,
        n_pairs=len(pair_i)
    )
    print(f"  Constructed {len(pair_i)} intra-complex mutation pairs across {len(unique_cmpx)} complexes.")
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
