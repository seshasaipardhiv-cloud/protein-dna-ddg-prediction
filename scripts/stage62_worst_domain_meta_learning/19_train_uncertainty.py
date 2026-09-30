"""
Stage 62 - Script 19: Train Uncertainty
Estimates predictive uncertainty from expert disagreement,
pseudo-domain Mahalanobis distance, and structural microenvironment density.
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import EmpiricalCovariance

def main():
    print("=== Stage 62 - Step 19: Train Uncertainty ===")
    
    gate_df = pd.read_csv("results/stage62/stage62_expert_gate.csv")
    feats_dev = np.load("results/stage62/expert_features_dev.npz")
    dev_df = pd.read_parquet("results/stage62/stage62_aligned_dev.parquet")
    
    # Combined feature space for domain density
    X_dev = np.column_stack([feats_dev['XA'], feats_dev['XB']])
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_dev)
    
    # Mahalanobis distance to training center
    cov = EmpiricalCovariance().fit(X_scaled)
    mahalanobis_dist = cov.mahalanobis(X_scaled)
    
    # Normalize components
    sigma_exp = gate_df['sigma_experts'].values
    consensus = gate_df['consensus'].values
    
    sigma_norm = (sigma_exp - np.min(sigma_exp)) / (np.max(sigma_exp) - np.min(sigma_exp) + 1e-6)
    dist_norm = (mahalanobis_dist - np.min(mahalanobis_dist)) / (np.max(mahalanobis_dist) - np.min(mahalanobis_dist) + 1e-6)
    
    # Composite predictive uncertainty score
    # U = 0.5 * sigma_disagreement + 0.3 * distance + 0.2 * (1 - consensus)
    composite_uncertainty = 0.5 * sigma_norm + 0.3 * dist_norm + 0.2 * (1.0 - consensus)
    
    # Partition into trust tiers (Section 26 Protected-region policy):
    # - Highly trusted (uncertainty < 33rd percentile)
    # - Uncertain (33rd to 75th percentile)
    # - OOD (uncertainty >= 75th percentile)
    q33, q75 = np.quantile(composite_uncertainty, [0.33, 0.75])
    trust_tier = np.where(composite_uncertainty <= q33, 'highly_trusted',
                 np.where(composite_uncertainty <= q75, 'uncertain', 'ood'))
                 
    out_df = pd.DataFrame({
        'mutation_id': gate_df['mutation_id'].values,
        'complex_id': gate_df['complex_id'].values,
        'fold': gate_df['fold'].values,
        'sigma_experts': sigma_exp,
        'consensus': consensus,
        'mahalanobis_dist': mahalanobis_dist,
        'composite_uncertainty': composite_uncertainty,
        'trust_tier': trust_tier
    })
    
    out_path = "results/stage62/stage62_uncertainty.csv"
    out_df.to_csv(out_path, index=False)
    print(f"Saved uncertainty metrics to {out_path} ({out_df.shape})")
    print(f"  Trust tier distribution: {out_df['trust_tier'].value_counts().to_dict()}")
    print(f"  Mean uncertainty: {np.mean(composite_uncertainty):.4f}, Max: {np.max(composite_uncertainty):.4f}")

if __name__ == "__main__":
    main()
