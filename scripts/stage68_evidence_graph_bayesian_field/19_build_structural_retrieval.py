"""
Stage 68 - Script 19: Structural Analogue Retrieval
Performs case-based retrieval under strict LOCO isolation:
  - Queries structural library of experimental mutations
  - Retrieves top-k structural analogues strictly excluding the query complex
  - Computes similarity-weighted empirical prediction
Outputs:
  results/stage68/stage68_structural_retrieval.npz
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 19: Structural Analogue Retrieval ===")
    
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    cmpx_dev = np.asarray(df_dev['complex_id'].values)
    
    # Joint structural embedding for retrieval:
    # Multiscale graph features (32) + interface physics (16)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'][:, :32], bm_feats['multiscale_graph_feats'][:, :32]])
    phys_all = np.vstack([tr_feats['phys_feats'][:, :16], bm_feats['phys_feats'][:, :16]])
    
    scaler_ms = StandardScaler().fit(ms_all)
    scaler_phys = StandardScaler().fit(phys_all)
    
    Z_dev = np.hstack([scaler_ms.transform(tr_feats['multiscale_graph_feats'][:, :32]),
                       scaler_phys.transform(tr_feats['phys_feats'][:, :16])])
    Z_bm  = np.hstack([scaler_ms.transform(bm_feats['multiscale_graph_feats'][:, :32]),
                       scaler_phys.transform(bm_feats['phys_feats'][:, :16])])
                       
    N_dev = len(y_dev)
    N_bm  = len(Z_bm)
    k = 10
    
    # 1. Dev OOF retrieval (strictly masking same-complex neighbours)
    sim_dev = cosine_similarity(Z_dev)
    is_same_cmpx = (cmpx_dev[:, None] == cmpx_dev[None, :])
    sim_dev[is_same_cmpx] = -1.0 # Mask intra-complex instances
    
    pred_ret_oof = np.zeros(N_dev, dtype=np.float32)
    for i in range(N_dev):
        top_k = np.argsort(sim_dev[i])[-k:]
        weights = np.maximum(sim_dev[i, top_k], 0.0)
        if np.sum(weights) > 1e-6:
            weights = weights / np.sum(weights)
            pred_ret_oof[i] = np.dot(weights, y_dev[top_k])
        else:
            pred_ret_oof[i] = np.mean(y_dev)
            
    # 2. Benchmark retrieval (retrieves from dev library)
    sim_bm = cosine_similarity(Z_bm, Z_dev)
    pred_ret_bm = np.zeros(N_bm, dtype=np.float32)
    for i in range(N_bm):
        top_k = np.argsort(sim_bm[i])[-k:]
        weights = np.maximum(sim_bm[i, top_k], 0.0)
        if np.sum(weights) > 1e-6:
            weights = weights / np.sum(weights)
            pred_ret_bm[i] = np.dot(weights, y_dev[top_k])
        else:
            pred_ret_bm[i] = np.mean(y_dev)
            
    sse_ret = float(np.sum((y_dev - pred_ret_oof)**2))
    r_ret = float(np.corrcoef(y_dev, pred_ret_oof)[0, 1])
    print(f"  Structural Retrieval LOCO SSE: {sse_ret:.2f} (r = {r_ret:.4f})")
    
    out_path = "results/stage68/stage68_structural_retrieval.npz"
    np.savez_compressed(
        out_path,
        pred_ret_oof=pred_ret_oof,
        pred_ret_bm=pred_ret_bm
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
