"""
Stage 68 - Script 17: Cross-DNA Transfer Specialist
Models nucleic acid environment, groove geometry, phosphate contacts, and stacking:
  - Base-step geometry and groove deformation
  - DNA-specific contact shell and phosphate interactions
Trained under 5-fold LOCO GroupKFold.
Outputs:
  results/stage68/stage68_dna_field.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 68 - Step 17: Cross-DNA Transfer Specialist ===")
    
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    # DNA channel features: Delta graph (64) + Physics (38) + Multiscale inner shell (32)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'][:, :64], bm_feats['multiscale_graph_feats'][:, :64]])
    pca_dna = PCA(n_components=32, random_state=42).fit(ms_all)
    dna_shell_dev = pca_dna.transform(tr_feats['multiscale_graph_feats'][:, :64])
    dna_shell_bm  = pca_dna.transform(bm_feats['multiscale_graph_feats'][:, :64])
    
    X_dna_dev = np.hstack([tr_feats['delta_graph_feats'], tr_feats['phys_feats'], dna_shell_dev])
    X_dna_bm  = np.hstack([bm_feats['delta_graph_feats'],  bm_feats['phys_feats'],  dna_shell_bm])
    
    scaler = StandardScaler()
    X_dna_dev_s = scaler.fit_transform(X_dna_dev)
    X_dna_bm_s  = scaler.transform(X_dna_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_dna_oof = np.zeros_like(y_dev)
    for train_idx, val_idx in gkf.split(X_dna_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_dna_dev_s[train_idx], y_dev[train_idx])
        pred_dna_oof[val_idx] = reg.predict(X_dna_dev_s[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_dna_dev_s, y_dev)
    pred_dna_bm = final_reg.predict(X_dna_bm_s)
    
    sse_dna = float(np.sum((y_dev - pred_dna_oof)**2))
    r_dna = float(np.corrcoef(y_dev, pred_dna_oof)[0, 1])
    print(f"  DNA Field LOCO SSE: {sse_dna:.2f} (r = {r_dna:.4f})")
    
    out_path = "results/stage68/stage68_dna_field.npz"
    np.savez_compressed(
        out_path,
        pred_dna_oof=pred_dna_oof.astype(np.float32),
        pred_dna_bm=pred_dna_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
