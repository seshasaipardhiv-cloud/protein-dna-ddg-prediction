"""
Stage 68 - Script 16: Cross-Protein Transfer Specialist
Models empirical mutation laws across structurally analogous protein interface positions:
  - Leverages evolutionary embeddings (ESM 1280-dim)
  - Multiscale structural graph shell (448-dim)
  - Residue environment and secondary structure
Trained under 5-fold LOCO GroupKFold.
Outputs:
  results/stage68/stage68_protein_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 68 - Step 16: Cross-Protein Transfer Specialist ===")
    
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # Compress ESM (1280 -> 48) and multiscale (448 -> 32)
    esm_all = np.vstack([tr_feats['esm_feats'], bm_feats['esm_feats']])
    pca_esm = PCA(n_components=48, random_state=42).fit(esm_all)
    esm_dev = pca_esm.transform(tr_feats['esm_feats'])
    esm_bm  = pca_esm.transform(bm_feats['esm_feats'])
    
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_ms = PCA(n_components=32, random_state=42).fit(ms_all)
    ms_dev = pca_ms.transform(tr_feats['multiscale_graph_feats'])
    ms_bm  = pca_ms.transform(bm_feats['multiscale_graph_feats'])
    
    # Protein specialist feature vector: [ESM (48), MS (32), WT_graph (64)] = 144 dims
    X_prot_dev = np.hstack([esm_dev, ms_dev, tr_feats['wt_graph_feats']])
    X_prot_bm  = np.hstack([esm_bm,  ms_bm,  bm_feats['wt_graph_feats']])
    
    scaler = StandardScaler()
    X_prot_dev_s = scaler.fit_transform(X_prot_dev)
    X_prot_bm_s  = scaler.transform(X_prot_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_prot_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_prot_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_prot_dev_s[train_idx], y_dev[train_idx])
        pred_prot_oof[val_idx] = reg.predict(X_prot_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_prot_dev_s, y_dev)
    pred_prot_bm = final_reg.predict(X_prot_bm_s)
    
    sse_prot = float(np.sum((y_dev - pred_prot_oof)**2))
    r_prot = float(np.corrcoef(y_dev, pred_prot_oof)[0, 1])
    print(f"  Protein Field LOCO SSE: {sse_prot:.2f} (r = {r_prot:.4f})")
    
    out_path = "results/stage68/stage68_protein_field.npz"
    np.savez_compressed(
        out_path,
        pred_prot_oof=pred_prot_oof.astype(np.float32),
        pred_prot_bm=pred_prot_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
