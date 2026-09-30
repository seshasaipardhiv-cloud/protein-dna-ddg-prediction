"""
Stage 62 - Script 04: Generate Pseudo-Domains
Constructs 60-120 synthetic unseen-domain environments from development mutations
across structural, mutational, physical K-means, and complex cluster partitions.
"""

import os
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 04: Generate Pseudo-Domains ===")
    
    dev_path = "results/stage62/stage62_aligned_dev.parquet"
    reg_path = "results/stage62/stage62_domain_registry.csv"
    
    df_dev = pd.read_parquet(dev_path)
    df_reg = pd.read_csv(reg_path)
    
    # 1. Feature-based K-Means Domains (64 clusters)
    feature_cols = [c for c in df_dev.columns if c not in [
        'complex_id', 'wild_type', 'mutant', 'fold', 'y_true', 'y_stage59_dev', 'e_59', 'source', 'temperature'
    ] and df_dev[c].dtype in ['float64', 'int64', 'float32', 'int32'] and df_dev[c].std() > 1e-5]
    
    X = df_dev[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    kmeans_64 = KMeans(n_clusters=64, random_state=42, n_init=10)
    domain_kmeans = kmeans_64.fit_predict(X_scaled)
    
    # 2. Structural Regime Cross-Combinations
    # density x exposure x dna_regime
    domain_struct = df_reg['density_regime'] + '__' + df_reg['exposure_regime'] + '__' + df_reg['dna_regime']
    struct_codes, _ = pd.factorize(domain_struct)
    
    # 3. Mutational Regime Cross-Combinations
    # charge_change x aromatic_involved x volume_disrupt x hydropathy_shift
    domain_mut = df_reg['charge_change'] + '__' + df_reg['aromatic_involved'] + '__' + df_reg['volume_disrupt']
    mut_codes, _ = pd.factorize(domain_mut)
    
    # 4. Joint Structural-Mutational Domains
    domain_joint = df_reg['density_regime'] + '__' + df_reg['charge_change'] + '__' + df_reg['aromatic_involved']
    joint_codes, _ = pd.factorize(domain_joint)
    
    # 5. PDB Complex Clusters (Structural grouping of 258 complexes into 48 clusters)
    complex_features = df_dev.groupby('complex_id')[feature_cols].mean()
    complex_scaler = StandardScaler()
    X_complex_scaled = complex_scaler.fit_transform(complex_features.values)
    kmeans_complex = KMeans(n_clusters=48, random_state=42, n_init=10)
    complex_cluster_map = dict(zip(complex_features.index, kmeans_complex.fit_predict(X_complex_scaled)))
    domain_complex = df_dev['complex_id'].map(complex_cluster_map).values
    
    # Store domains in dataframe
    domains_df = pd.DataFrame({
        'mutation_id': np.arange(len(df_dev)),
        'complex_id': df_dev['complex_id'].values,
        'fold': df_dev['fold'].values,
        'y_true': df_dev['y_true'].values,
        'y_stage59_dev': df_dev['y_stage59_dev'].values,
        'e_59': df_dev['e_59'].values,
        'domain_kmeans_64': domain_kmeans,
        'domain_struct': struct_codes,
        'domain_mut': mut_codes,
        'domain_joint': joint_codes,
        'domain_complex_cluster': domain_complex
    })
    
    out_domains = "results/stage62/stage62_pseudo_domains.parquet"
    domains_df.to_parquet(out_domains, index=False)
    print(f"Saved pseudo-domains to {out_domains}")
    print(f"  domain_kmeans_64 unique: {domains_df['domain_kmeans_64'].nunique()}")
    print(f"  domain_struct unique:    {domains_df['domain_struct'].nunique()}")
    print(f"  domain_mut unique:       {domains_df['domain_mut'].nunique()}")
    print(f"  domain_joint unique:     {domains_df['domain_joint'].nunique()}")
    print(f"  domain_complex unique:   {domains_df['domain_complex_cluster'].nunique()}")
    
    # Compute Stage 59 baseline metrics across primary pseudo-domains (kmeans_64)
    metrics_list = []
    for d_id, group in domains_df.groupby('domain_kmeans_64'):
        n_mut = len(group)
        n_comp = group['complex_id'].nunique()
        sse_s59 = float(np.sum(group['e_59'] ** 2))
        mse_s59 = sse_s59 / n_mut
        mae_s59 = float(np.mean(np.abs(group['e_59'])))
        metrics_list.append({
            'domain_id': d_id,
            'domain_type': 'kmeans_64',
            'n_mutations': n_mut,
            'n_complexes': n_comp,
            'stage59_sse': sse_s59,
            'stage59_mse': mse_s59,
            'stage59_mae': mae_s59
        })
        
    metrics_df = pd.DataFrame(metrics_list)
    metrics_path = "results/stage62/stage62_pseudo_domain_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"Saved pseudo-domain baseline metrics to {metrics_path} ({len(metrics_df)} domains)")
    print(f"  Mean domain MSE: {metrics_df['stage59_mse'].mean():.4f}, Max domain MSE: {metrics_df['stage59_mse'].max():.4f}")

if __name__ == "__main__":
    main()
