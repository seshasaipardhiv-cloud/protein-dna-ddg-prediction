"""
Stage 62 - Script 05: Generate Adversarial Domains
Mines hard pseudo-domains where candidate residual models fail relative to Stage 59,
and trains a hardness model to construct an adversarial curriculum.
"""

import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 62 - Step 05: Generate Adversarial Domains ===")
    
    dev_path = "results/stage62/stage62_aligned_dev.parquet"
    domains_path = "results/stage62/stage62_pseudo_domains.parquet"
    
    df_dev = pd.read_parquet(dev_path)
    df_dom = pd.read_parquet(domains_path)
    
    feature_cols = [c for c in df_dev.columns if c not in [
        'complex_id', 'wild_type', 'mutant', 'fold', 'y_true', 'y_stage59_dev', 'e_59', 'source', 'temperature'
    ] and df_dev[c].dtype in ['float64', 'int64', 'float32', 'int32'] and df_dev[c].std() > 1e-5]
    
    X = df_dev[feature_cols].values
    y_res = df_dev['e_59'].values
    
    # Train candidate residual model with out-of-fold predictions
    oof_cand = np.zeros(len(df_dev))
    for f in sorted(df_dev['fold'].unique()):
        idx_train = np.where(df_dev['fold'] != f)[0]
        idx_val = np.where(df_dev['fold'] == f)[0]
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[idx_train])
        X_va = scaler.transform(X[idx_val])
        
        ridge = Ridge(alpha=10.0, random_state=42)
        ridge.fit(X_tr, y_res[idx_train])
        oof_cand[idx_val] = ridge.predict(X_va)
        
    df_dom['cand_pred_residual'] = oof_cand
    df_dom['cand_total_pred'] = df_dom['y_stage59_dev'] + oof_cand
    
    # Compute per-domain Delta SSE: SSE_cand - SSE_s59
    hard_metrics = []
    for d_id, group in df_dom.groupby('domain_kmeans_64'):
        n_mut = len(group)
        n_comp = group['complex_id'].nunique()
        y_t = group['y_true'].values
        y_59 = group['y_stage59_dev'].values
        y_c = group['cand_total_pred'].values
        
        sse_59 = float(np.sum((y_t - y_59) ** 2))
        sse_c = float(np.sum((y_t - y_c) ** 2))
        delta_sse = sse_c - sse_59
        
        hard_metrics.append({
            'domain_id': d_id,
            'n_mutations': n_mut,
            'n_complexes': n_comp,
            'stage59_sse': sse_59,
            'cand_sse': sse_c,
            'delta_sse': delta_sse,
            'mse_s59': sse_59 / n_mut,
            'mse_cand': sse_c / n_mut,
            'delta_mse': (sse_c - sse_59) / n_mut
        })
        
    df_hard = pd.DataFrame(hard_metrics)
    
    # Fit hardness model predicting delta_mse from mean domain features
    domain_features = df_dev.groupby(df_dom['domain_kmeans_64'])[feature_cols].mean()
    X_dom = domain_features.loc[df_hard['domain_id']].values
    y_hardness = df_hard['delta_mse'].values
    
    rf = RandomForestRegressor(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(X_dom, y_hardness)
    df_hard['predicted_hardness'] = rf.predict(X_dom)
    
    # Adversarial curriculum weights: prioritize hard domains
    # Softmax on predicted hardness + positive delta_sse
    rank_score = df_hard['delta_mse'] + np.maximum(0, df_hard['predicted_hardness'])
    df_hard['adversarial_weight'] = np.exp(rank_score - rank_score.max()) / np.sum(np.exp(rank_score - rank_score.max()))
    
    out_path = "results/stage62/stage62_hard_domain_metrics.csv"
    df_hard.to_csv(out_path, index=False)
    print(f"Saved adversarial hard domain metrics to {out_path} ({len(df_hard)} domains)")
    print(f"  Domains with candidate degradation (Delta SSE > 0): {(df_hard['delta_sse'] > 0).sum()} / {len(df_hard)}")
    print(f"  Max Delta SSE degradation: {df_hard['delta_sse'].max():.4f}")
    print(f"  Min Delta SSE (improvement): {df_hard['delta_sse'].min():.4f}")

if __name__ == "__main__":
    main()
