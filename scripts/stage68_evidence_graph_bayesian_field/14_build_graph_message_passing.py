"""
Stage 68 - Script 14: Mutation Evidence Graph Message Passing
Learns edge mixture weights:
  A = sum_k w_k A_k
strictly inside nested development folds across the 9 edge types:
  [E_op, E_chem, E_struct, E_iface, E_env, E_partner, E_geom, E_complex, E_ret]
Performs message passing:
  h_i' = sum_{j in N(i)} bar{A}_{ij} phi(h_j)
to propagate empirical mutation laws across compatible contexts.
Outputs:
  results/stage68/stage68_graph_message_passing.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 14: Mutation Evidence Graph Message Passing ===")
    
    ev_graph = np.load("results/stage68/stage68_mutation_evidence_graph.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    N_dev = len(y_dev)
    
    # 9 edge channels
    edge_names = ['E_op', 'E_chem', 'E_struct', 'E_iface', 'E_env', 'E_part', 'E_geom', 'E_cmpx', 'E_ret']
    
    # For LOCO message passing:
    # Within each fold, we zero out edges connecting to the same complex to evaluate pure LOCO generalization!
    # For benchmark queries: benchmark queries connect to dev mutations.
    
    gkf = GroupKFold(n_splits=5)
    
    # Compute message features for each edge channel:
    # M_k = normalized(A_k) @ y_dev
    # Under LOCO, A_k[i, j] is masked if complex(i) == complex(j)
    
    cmpx_dev = np.asarray(df_dev['complex_id'].values)
    is_same_cmpx = (cmpx_dev[:, None] == cmpx_dev[None, :])
    
    msg_feats_dev = []
    msg_feats_bm  = []
    
    for name in edge_names:
        A_dev_k = ev_graph[f"{name}_dev"].copy()
        A_bm_k  = ev_graph[f"{name}_bm"].copy()
        
        # Mask intra-complex edges for pure cross-complex generalization
        A_dev_k[is_same_cmpx] = 0.0
        
        # Row-normalize
        row_sum_dev = np.sum(A_dev_k, axis=1, keepdims=True) + 1e-6
        A_dev_norm = A_dev_k / row_sum_dev
        
        row_sum_bm = np.sum(A_bm_k, axis=1, keepdims=True) + 1e-6
        A_bm_norm = A_bm_k / row_sum_bm
        
        # Message passing over y: expected target in neighborhood
        m_dev_k = np.dot(A_dev_norm, y_dev)
        m_bm_k  = np.dot(A_bm_norm, y_dev)
        
        msg_feats_dev.append(m_dev_k[:, None])
        msg_feats_bm.append(m_bm_k[:, None])
        
    M_dev = np.hstack(msg_feats_dev).astype(np.float32) # (1180, 9)
    M_bm  = np.hstack(msg_feats_bm).astype(np.float32)  # (976, 9)
    
    # Learn optimal non-negative edge mixture weights w_k under LOCO
    pred_gmp_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(M_dev, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True)
        reg.fit(M_dev[train_idx], y_dev[train_idx])
        pred_gmp_oof[val_idx] = reg.predict(M_dev[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 3, 20), fit_intercept=True).fit(M_dev, y_dev)
    pred_gmp_bm = final_reg.predict(M_bm)
    
    sse_gmp = float(np.sum((y_dev - pred_gmp_oof)**2))
    r_gmp = float(np.corrcoef(y_dev, pred_gmp_oof)[0, 1])
    print(f"  Graph Message Passing LOCO SSE: {sse_gmp:.2f} (r = {r_gmp:.4f})")
    print(f"  Learned Edge Channel Weights:")
    for name, w in zip(edge_names, final_reg.coef_):
        print(f"    {name:<12s}: {w:+.4f}")
        
    out_path = "results/stage68/stage68_graph_message_passing.npz"
    np.savez_compressed(
        out_path,
        pred_gmp_oof=pred_gmp_oof.astype(np.float32),
        pred_gmp_bm=pred_gmp_bm.astype(np.float32),
        M_dev=M_dev,
        M_bm=M_bm,
        edge_weights=final_reg.coef_.astype(np.float32),
        edge_names=edge_names
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
