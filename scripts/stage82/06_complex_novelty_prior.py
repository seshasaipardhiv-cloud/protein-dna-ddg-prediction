"""
Stage 82 - Script 06: Complex-Level Structural Novelty Prior
Estimates complex-level structural novelty U_complex using label-free physical interface metrics:
  - distance to training structural archetype centroids
  - self-supervised latent embedding novelty
  - DNA groove geometry and conformational ensemble dispersion
High novelty complexes receive conservative correction dampening:
  D_complex = 1.0 / (1.0 + 0.5 * U_complex)
Outputs:
  results/stage82/STAGE82_COMPLEX_PRIOR.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import pairwise_distances

def main():
    print("=== Stage 82 - Step 06: Complex-Level Structural Novelty Prior ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id', 'archetype_name']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    
    # Aggregate features by complex
    cmpx_df = df.groupby(['complex_id', 'split', 'pdb_id', 'archetype_id', 'archetype_name', 'is_locked_dev']).agg({
        'rmsd_raw_relaxed': 'mean',
        'structural_relaxation_intensity': 'mean',
        'ensemble_var_disp': 'mean',
        'contact_occupancy_wt': 'mean',
        'delta_e_wt_to_mut': 'mean',
        'ensemble_energy_dispersion': 'mean',
        'ssl_latent_0': 'mean',
        'ssl_latent_1': 'mean',
        'ssl_latent_2': 'mean',
        'ssl_latent_3': 'mean'
    }).reset_index()
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_var_disp',
        'contact_occupancy_wt',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion',
        'ssl_latent_0',
        'ssl_latent_1',
        'ssl_latent_2',
        'ssl_latent_3'
    ]
    
    # Compute centroid of training complexes
    train_mask = (cmpx_df['split'] == 'development') & (cmpx_df['is_locked_dev'] == 0)
    
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(cmpx_df.loc[train_mask, feature_cols].fillna(0.0))
    train_centroid = np.mean(X_tr, axis=0, keepdims=True)
    
    # Distance to training centroid for all complexes
    X_all = scaler.transform(cmpx_df[feature_cols].fillna(0.0))
    dists = pairwise_distances(X_all, train_centroid).flatten()
    
    # Normalize novelty to [0, 1] using robust sigmoid scaling
    # U_complex = 2 / (1 + exp(-dists / median_dist)) - 1
    med_dist = np.median(dists[train_mask])
    u_cmpx = 2.0 / (1.0 + np.exp(-dists / (med_dist + 1e-4))) - 1.0
    u_cmpx = np.clip(u_cmpx, 0.0, 1.0)
    
    # Correction dampening factor: D_complex = 1 / (1 + 0.5 * U_complex)
    damp_cmpx = 1.0 / (1.0 + 0.5 * u_cmpx)
    
    cmpx_df['distance_to_train_centroid'] = dists
    cmpx_df['u_complex_novelty'] = u_cmpx
    cmpx_df['dampening_factor_d'] = damp_cmpx
    
    print("\n  " + "="*70)
    print("  COMPLEX NOVELTY PRIOR SUMMARY")
    print("  " + "="*70)
    for s_name in ['development', 'benchmark']:
        sub = cmpx_df[cmpx_df['split'] == s_name]
        print(f"    Split: {s_name:15s} | Complexes: {len(sub):3d} | Mean U_cmpx: {sub['u_complex_novelty'].mean():.4f} | Mean Dampening: {sub['dampening_factor_d'].mean():.4f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'complex_id', 'pdb_id', 'is_locked_dev', 'archetype_name',
        'distance_to_train_centroid', 'u_complex_novelty', 'dampening_factor_d'
    ]
    df_out = cmpx_df[out_cols]
    out_csv = "results/stage82/STAGE82_COMPLEX_PRIOR.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Complex Novelty Prior ({len(df_out)} complexes) -> {out_csv}")

if __name__ == "__main__":
    main()
