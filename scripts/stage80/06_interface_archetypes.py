"""
Stage 80 - Script 06: Unsupervised Interface Structural Archetype Modeling
Discovers structural recognition archetypes across protein-DNA complexes
using label-free biophysical interface properties:
  - interface contact occupancy and rewiring
  - DNA groove geometry and bending flexibility
  - conformational relaxation intensity and ensemble variance
  - thermodynamic energy response
Clusters complexes into physical archetypes and assigns archetype IDs.
Outputs:
  results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 80 - Step 06: Unsupervised Interface Structural Archetypes ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Dynamic State and Thermodynamic Proxy
    dyn_file = "results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv"
    thermo_file = "results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv"
    
    df_dyn = pd.read_csv(dyn_file)
    df_thermo = pd.read_csv(thermo_file)
    
    # Merge on entry_idx and split
    df_merged = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    
    # 2. Aggregate features by Complex to cluster Complexes (unsupervised structural archetype)
    cmpx_features = df_merged.groupby(['complex_id', 'split']).agg({
        'rmsd_raw_relaxed': 'mean',
        'structural_relaxation_intensity': 'mean',
        'ensemble_var_disp': 'mean',
        'state_heterogeneity': 'mean',
        'contact_occupancy_wt': 'mean',
        'delta_contact_occupancy': 'mean',
        'delta_e_wt_to_mut': 'mean',
        'ensemble_energy_dispersion': 'mean'
    }).reset_index()
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_var_disp',
        'state_heterogeneity',
        'contact_occupancy_wt',
        'delta_contact_occupancy',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion'
    ]
    
    # Fit clustering ONLY on Training/Development Complexes (strict zero-leakage)
    dev_mask = cmpx_features['split'] == 'development'
    scaler = StandardScaler()
    X_dev = scaler.fit_transform(cmpx_features.loc[dev_mask, feature_cols].fillna(0.0))
    
    # 5 Structural Archetypes
    n_clusters = 5
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    dev_clusters = kmeans.fit_predict(X_dev)
    
    # Predict clusters for ALL complexes (transforming benchmark using training scaler/centers)
    X_all = scaler.transform(cmpx_features[feature_cols].fillna(0.0))
    all_clusters = kmeans.predict(X_all)
    cmpx_features['archetype_id'] = all_clusters
    
    # Determine archetype physical descriptions from cluster centroids
    cluster_centers = scaler.inverse_transform(kmeans.cluster_centers_)
    archetype_names = {}
    for c_id in range(n_clusters):
        c_mean = cluster_centers[c_id]
        # Describe archetype based on relaxation and contact occupancy
        rel_int = c_mean[1]
        var_d = c_mean[2]
        c_occ = c_mean[4]
        if rel_int > 0.8 and var_d > 0.05:
            archetype_names[c_id] = f"Archetype_{c_id}_High_Flexibility_Induced_Fit"
        elif c_occ > 0.62 and rel_int < 0.6:
            archetype_names[c_id] = f"Archetype_{c_id}_Rigid_Dense_Major_Groove"
        elif c_mean[6] > 10.0:
            archetype_names[c_id] = f"Archetype_{c_id}_High_Energy_Electrostatic_Strain"
        elif c_mean[5] < -0.05:
            archetype_names[c_id] = f"Archetype_{c_id}_Interface_Disruption_Sensitive"
        else:
            archetype_names[c_id] = f"Archetype_{c_id}_Balanced_Solvation_Stabilized"
            
    cmpx_features['archetype_name'] = cmpx_features['archetype_id'].map(archetype_names)
    
    # Map back to mutation rows
    cmpx_to_arch = dict(zip(cmpx_features['complex_id'], cmpx_features['archetype_id']))
    cmpx_to_name = dict(zip(cmpx_features['complex_id'], cmpx_features['archetype_name']))
    
    df_merged['archetype_id'] = df_merged['complex_id'].map(cmpx_to_arch)
    df_merged['archetype_name'] = df_merged['complex_id'].map(cmpx_to_name)
    
    # Save Archetype Assignments
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'archetype_id', 'archetype_name'
    ]
    df_arch = df_merged[out_cols]
    out_csv = "results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv"
    df_arch.to_csv(out_csv, index=False)
    
    print(f"  Saved Archetype Assignments: {len(df_arch)} rows -> {out_csv}")
    print("\n  Archetype Distribution across Complexes:")
    print(cmpx_features.groupby(['archetype_id', 'archetype_name'])['complex_id'].count())
    print("\n  Archetype Distribution in Benchmark Complexes:")
    print(cmpx_features[cmpx_features['split'] == 'benchmark'].groupby(['archetype_id', 'archetype_name'])['complex_id'].count())

if __name__ == "__main__":
    main()
