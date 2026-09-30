"""
Stage 68 - Script 21: Expert 1 - Heterogeneous Mutation Graph
Combines:
  - Multi-edge message passing M (9 edge channels)
  - Multiscale structural graph shell (32-dim)
  - Evolutionary embeddings (32-dim)
Trained under 5-fold LOCO GroupKFold.
Outputs:
  results/stage68/stage68_expert1_graph.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 68 - Step 21: Expert 1 - Heterogeneous Mutation Graph ===")
    
    gmp = np.load("results/stage68/stage68_graph_message_passing.npz")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # Message passing features (9) + PCA multiscale (32) + PCA ESM (32)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'][:, :64], bm_feats['multiscale_graph_feats'][:, :64]])
    pca_ms = PCA(n_components=32, random_state=42).fit(ms_all)
    ms_dev = pca_ms.transform(tr_feats['multiscale_graph_feats'][:, :64])
    ms_bm  = pca_ms.transform(bm_feats['multiscale_graph_feats'][:, :64])
    
    esm_all = np.vstack([tr_feats['esm_feats'], bm_feats['esm_feats']])
    pca_esm = PCA(n_components=32, random_state=42).fit(esm_all)
    esm_dev = pca_esm.transform(tr_feats['esm_feats'])
    esm_bm  = pca_esm.transform(bm_feats['esm_feats'])
    
    X_e1_dev = np.hstack([gmp['M_dev'], ms_dev, esm_dev])
    X_e1_bm  = np.hstack([gmp['M_bm'],  ms_bm,  esm_bm])
    
    scaler = StandardScaler()
    X_e1_dev_s = scaler.fit_transform(X_e1_dev)
    X_e1_bm_s  = scaler.transform(X_e1_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_e1_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_e1_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_e1_dev_s[train_idx], y_dev[train_idx])
        pred_e1_oof[val_idx] = reg.predict(X_e1_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_e1_dev_s, y_dev)
    pred_e1_bm = final_reg.predict(X_e1_bm_s)
    
    sse_e1 = float(np.sum((y_dev - pred_e1_oof)**2))
    r_e1 = float(np.corrcoef(y_dev, pred_e1_oof)[0, 1])
    print(f"  Expert 1 (Graph) LOCO SSE: {sse_e1:.2f} (r = {r_e1:.4f})")
    
    out_path = "results/stage68/stage68_expert1_graph.npz"
    np.savez_compressed(
        out_path,
        pred_e1_oof=pred_e1_oof.astype(np.float32),
        pred_e1_bm=pred_e1_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
