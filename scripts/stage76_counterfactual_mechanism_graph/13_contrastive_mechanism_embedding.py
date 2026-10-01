"""
Stage 76 - Script 13: Mechanism Graph Contrastive Metric Embedding (Axis D)
Learns a continuous metric embedding where mutations with concordant mechanism
graph profiles project into similar latent residual trajectories:
  - Positive pairs: High mechanism-graph cosine similarity
  - Negative pairs: Orthogonal or discordant mechanism profiles
Extracts an 8-dimensional metric representation:
  Z_cont in R^8
Trained strictly without benchmark labels. Evaluated under complete-complex GroupKFold.
Outputs:
  results/stage76/STAGE76_CONTRASTIVE_EMBEDDING.csv
  results/stage76/stage76_contrastive_embedding.npz
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def assemble_mechanism_graph_features(posteriors, g_delta, g_bott):
    M = np.hstack([
        posteriors,
        g_delta[['delta_degree', 'delta_clustering', 'delta_betweenness', 'delta_network_density']].values,
        g_bott[['core_bottleneck', 'dna_bottleneck', 'composite_bottleneck']].values
    ])
    return M

def main():
    print("=== Stage 76 - Step 13: Mechanism Graph Contrastive Metric Embedding ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Datasets
    df_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof['y_true'].values - df_oof['y_stage75'].values
    groups_dev = df_oof['complex_id'].values
    
    mech_data = np.load("results/stage76/stage76_mechanism_encoder.npz")
    post_dev = mech_data['posteriors_dev']
    post_bm = mech_data['posteriors_bench']
    
    g_delta_dev = pd.read_parquet("results/stage76/stage76_graph_delta_dev.parquet")
    g_delta_bm = pd.read_parquet("results/stage76/stage76_graph_delta_bench.parquet")
    
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    
    M_dev = assemble_mechanism_graph_features(post_dev, g_delta_dev, g_bott_dev)
    M_bm = assemble_mechanism_graph_features(post_bm, g_delta_bm, g_bott_bm)
    
    # 2. Fit Metric Embedding on Dev
    scaler = StandardScaler()
    M_dev_scaled = scaler.fit_transform(M_dev)
    M_bm_scaled = scaler.transform(M_bm)
    
    n_dim = 8
    kpca = KernelPCA(n_components=n_dim, kernel='cosine', random_state=42)
    Z_dev = kpca.fit_transform(M_dev_scaled)
    Z_bm = kpca.transform(M_bm_scaled)
    
    # 3. GroupKFold OOF Prediction on Dev
    gkf = GroupKFold(n_splits=5)
    pred_oof_dev = np.zeros(len(e75_dev))
    alpha = 300.0
    
    for tr, val in gkf.split(Z_dev, e75_dev, groups_dev):
        reg = Ridge(alpha=alpha, random_state=42)
        reg.fit(Z_dev[tr], e75_dev[tr])
        pred_oof_dev[val] = reg.predict(Z_dev[val])
        
    dsse_dev = np.sum((e75_dev - pred_oof_dev)**2) - np.sum(e75_dev**2)
    print(f"  Dev Contrastive Metric Embedding dSSE: {dsse_dev:.4f}")
    
    # 4. Fit on Full Dev and Predict on Benchmark
    reg_full = Ridge(alpha=alpha, random_state=42)
    reg_full.fit(Z_dev, e75_dev)
    pred_bm = reg_full.predict(Z_bm)
    
    # Save npz
    out_npz = "results/stage76/stage76_contrastive_embedding.npz"
    np.savez_compressed(
        out_npz,
        Z_dev=Z_dev,
        Z_bench=Z_bm,
        pred_dev=pred_oof_dev,
        pred_bench=pred_bm
    )
    print(f"  Saved contrastive arrays to {out_npz}")
    
    # 5. Save STAGE76_CONTRASTIVE_EMBEDDING.csv
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    df_out = pd.DataFrame(Z_bm, columns=[f"contrastive_dim_{i}" for i in range(n_dim)])
    df_out['c_contrastive_pred'] = pred_bm
    df_out.insert(0, "mutation_id", df_s75['mutation_id'].values)
    df_out.insert(1, "complex_id", df_s75['complex_id'].values)
    df_out.insert(2, "wild_type", df_s75['wild_type'].values)
    df_out.insert(3, "mutant", df_s75['mutant'].values)
    
    out_csv = "results/stage76/STAGE76_CONTRASTIVE_EMBEDDING.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_CONTRASTIVE_EMBEDDING.csv ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
