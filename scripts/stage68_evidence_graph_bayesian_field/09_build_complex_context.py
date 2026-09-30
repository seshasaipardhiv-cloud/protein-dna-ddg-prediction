"""
Stage 68 - Script 09: Complete-Complex Evidence Aggregator
For an unseen complex C, constructs target-free context:
  C^* = Agg(G_C, I_C, P_C, D_C, S_C)
aggregating structural invariants, interface size, contact density, and geometry
across the complex without using any labels.
Outputs:
  results/stage68/stage68_complex_context.npz
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 68 - Step 09: Complete-Complex Context Aggregator ===")
    
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    df_bm  = pd.read_csv("results/stage66/STAGE66_PREDICTIONS.csv")
    tr_feats = np.load("data/stage2_features/stage2_master_train_features.npz")
    bm_feats = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    
    cmpx_dev = np.asarray(df_dev['complex_id'].values)
    cmpx_bm  = np.asarray(df_bm['complex_id'].values)
    
    # Feature matrix for aggregation: interface physics (38) + multiscale graph (top-32)
    ms_all = np.vstack([tr_feats['multiscale_graph_feats'], bm_feats['multiscale_graph_feats']])
    pca_ms = PCA(n_components=32, random_state=42).fit(ms_all)
    ms_dev_red = pca_ms.transform(tr_feats['multiscale_graph_feats'])
    ms_bm_red  = pca_ms.transform(bm_feats['multiscale_graph_feats'])
    
    F_dev = np.hstack([tr_feats['phys_feats'], ms_dev_red]) # 38 + 32 = 70 dims
    F_bm  = np.hstack([bm_feats['phys_feats'], ms_bm_red])
    
    # Aggregate within each complex (mean + std + max)
    def aggregate_complexes(F, cmpx_array):
        unique_cmpx = np.unique(cmpx_array)
        cmpx_agg = {}
        for c in unique_cmpx:
            idx = np.where(cmpx_array == c)[0]
            F_c = F[idx]
            mean_c = np.mean(F_c, axis=0)
            std_c  = np.std(F_c, axis=0) if len(idx) > 1 else np.zeros_like(mean_c)
            max_c  = np.max(F_c, axis=0)
            agg_vec = np.concatenate([mean_c, std_c, max_c]) # 70 * 3 = 210 dims
            cmpx_agg[c] = agg_vec
            
        # Map back to mutation rows
        N = len(cmpx_array)
        C_star = np.array([cmpx_agg[c] for c in cmpx_array], dtype=np.float32)
        return C_star, cmpx_agg
        
    print("  Aggregating dev complexes...")
    C_star_dev_raw, _ = aggregate_complexes(F_dev, cmpx_dev)
    print("  Aggregating benchmark complexes...")
    C_star_bm_raw, _  = aggregate_complexes(F_bm, cmpx_bm)
    
    # Project aggregated context to 32 dimensions via PCA
    scaler = StandardScaler()
    C_star_all = np.vstack([C_star_dev_raw, C_star_bm_raw])
    scaler.fit(C_star_all)
    C_star_dev_s = scaler.transform(C_star_dev_raw)
    C_star_bm_s  = scaler.transform(C_star_bm_raw)
    
    pca_cmpx = PCA(n_components=32, random_state=42).fit(C_star_all)
    C_star_dev = pca_cmpx.transform(C_star_dev_s).astype(np.float32)
    C_star_bm  = pca_cmpx.transform(C_star_bm_s).astype(np.float32)
    
    out_path = "results/stage68/stage68_complex_context.npz"
    np.savez_compressed(
        out_path,
        C_star_dev=C_star_dev,
        C_star_bm=C_star_bm,
        n_complexes_dev=len(np.unique(cmpx_dev)),
        n_complexes_bm=len(np.unique(cmpx_bm))
    )
    print(f"  Complex context aggregated. Dimension: {C_star_dev.shape[1]}")
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
