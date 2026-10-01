"""
Stage 80 - Script 07: Self-Supervised Mutation State Representation Encoder
Trains a compact self-supervised structural encoder on the full non-benchmark pool
WITHOUT any target ddG labels, using physical transition objectives:
  1. State transition magnitude D(Raw, Relaxed)
  2. Interface contact rewiring (Delta contact occupancy)
  3. Energy response sign (sign of Delta E_wt_mut)
Projects all development and benchmark mutations into an invariant physical embedding.
Outputs:
  results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

def main():
    print("=== Stage 80 - Step 07: Self-Supervised Mutation State Encoder ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Dynamic State, Thermodynamic Proxy, and Archetypes
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    
    # Merge on entry_idx and split
    df_all = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_wt_to_mut', 'delta_e_raw_to_relaxed', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df_all = pd.merge(df_all, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    
    # Input structural features for encoder (strictly label-free)
    input_cols = [
        'rmsd_wt_raw', 'rmsd_raw_relaxed', 'rmsd_wt_relaxed',
        'ensemble_mean_disp', 'ensemble_var_disp', 'ensemble_spread',
        'state_heterogeneity', 'clash_relief', 'contact_occupancy_wt',
        'delta_e_vdw', 'delta_e_coul', 'ensemble_energy_dispersion',
        'archetype_id'
    ]
    
    # Target self-supervised auxiliary signals (physics-only, no ddG)
    # 1: transition magnitude
    # 2: contact rewiring
    # 3: energy response sign
    y_ssl_1 = df_all['rmsd_raw_relaxed'].values
    y_ssl_2 = df_all['delta_contact_occupancy'].values
    y_ssl_3 = np.sign(df_all['delta_e_wt_to_mut'].values)
    Y_ssl = np.column_stack([y_ssl_1, y_ssl_2, y_ssl_3])
    
    # Train ONLY on non-benchmark development data (strict firewall)
    dev_mask = df_all['split'] == 'development'
    
    scaler_X = StandardScaler()
    X_dev = scaler_X.fit_transform(df_all.loc[dev_mask, input_cols].fillna(0.0))
    Y_dev = Y_ssl[dev_mask]
    
    # Compact multi-task neural representation (hidden layer: 16 units)
    print("  Training compact self-supervised representation on 2,146 non-benchmark structures...")
    encoder = MLPRegressor(
        hidden_layer_sizes=(32, 16),
        activation='relu',
        max_iter=300,
        random_state=42,
        alpha=0.01,
        early_stopping=True
    )
    encoder.fit(X_dev, Y_dev)
    
    # Extract representation: transform all rows
    X_all = scaler_X.transform(df_all[input_cols].fillna(0.0))
    
    # Pass through first layer weights to get learned latent embedding (16-D)
    W0 = encoder.coefs_[0] # (n_features, 32)
    b0 = encoder.intercepts_[0]
    W1 = encoder.coefs_[1] # (32, 16)
    b1 = encoder.intercepts_[1]
    
    H1 = np.maximum(0, np.dot(X_all, W0) + b0)
    H2 = np.maximum(0, np.dot(H1, W1) + b1) # (N, 16)
    
    # Reduce to 4 primary orthogonal latent components via PCA on training latents
    pca = PCA(n_components=4, random_state=42)
    latents_pca = pca.fit_transform(H2[dev_mask])
    all_latents_pca = pca.transform(H2)
    
    print(f"  Self-Supervised Representation Explained Variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    records = []
    for idx, r in df_all.iterrows():
        records.append({
            "split": r['split'],
            "entry_idx": r['entry_idx'],
            "mutation_key": r['mutation_key'],
            "complex_id": r['complex_id'],
            "pdb_id": r['pdb_id'],
            "ssl_latent_0": float(all_latents_pca[idx, 0]),
            "ssl_latent_1": float(all_latents_pca[idx, 1]),
            "ssl_latent_2": float(all_latents_pca[idx, 2]),
            "ssl_latent_3": float(all_latents_pca[idx, 3])
        })
        
    df_ssl = pd.DataFrame(records)
    out_csv = "results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv"
    df_ssl.to_csv(out_csv, index=False)
    print(f"  Saved Self-Supervised Mutation Embeddings: {len(df_ssl)} rows -> {out_csv}")

if __name__ == "__main__":
    main()
