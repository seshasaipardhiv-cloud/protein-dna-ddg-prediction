"""
Stage 85 - Script 05: Unsupervised Mechanism Discovery on Transition Vectors
Discovers biophysical mechanism clusters from development-only transition vectors:
  Z = [Delta graph, Delta energy, Delta DNA, Delta solvent, Delta packing]
Fits a Gaussian Mixture Model (GMM) strictly inside the development universe (N=2,146).
Discovers interpretable biophysical mechanism states:
- Cluster 0: Electrostatic Rewiring
- Cluster 1: Direct H-Bond Disruption
- Cluster 2: Packing / Cavity Transition
- Cluster 3: DNA Groove Deformation
- Cluster 4: Solvent Exposure Transition
- Cluster 5: Neutral / Mixed Transition
Infers cluster posterior probabilities label-free across all mutations.
Outputs:
  results/stage85/STAGE85_MECHANISM_CLUSTERS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 85 - Step 05: Unsupervised Mechanism Discovery (GMM) ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Transition Dataset, Graph Deltas, Energy, and DNA Features
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_paired = pd.read_csv("results/stage85/STAGE85_PAIRED_GRAPH.csv")
    
    print(f"  Assembling transition vector Z for {len(df_trans)} mutations...")
    
    # Transition features for Z:
    # 1. Delta graph: delta_graph_degree, delta_polar_edges, g_delta_edge_flux
    # 2. Delta energy: delta_E_elec, delta_E_vdw, delta_E_hb, delta_E_solv
    # 3. Delta DNA: delta_dna_roll, delta_dna_groove
    # 4. Delta solvent: delta_sasa
    # 5. Delta packing: delta_packing
    
    Z_df = pd.DataFrame({
        "delta_graph_degree": df_trans['delta_graph_degree'],
        "delta_polar_edges": df_trans['delta_polar_edges'],
        "g_delta_edge_flux": df_paired['g_delta_edge_flux'],
        "delta_E_elec": df_energy['delta_E_elec'],
        "delta_E_vdw": df_energy['delta_E_vdw'],
        "delta_E_hb": df_energy['delta_E_hb'],
        "delta_E_solv": df_energy['delta_E_solv'],
        "delta_dna_roll": df_trans['delta_dna_roll'],
        "delta_dna_groove": df_trans['delta_dna_groove'],
        "delta_sasa": df_trans['delta_sasa'],
        "delta_packing": df_trans['delta_packing']
    })
    
    dev_mask = (df_trans['split'] == 'dev').values
    Z_dev = Z_df[dev_mask].values
    Z_all = Z_df.values
    
    # 2. Fit Scaler and GMM STRICTLY on Development Pool
    scaler = StandardScaler()
    Z_dev_scaled = scaler.fit_transform(Z_dev)
    Z_all_scaled = scaler.transform(Z_all)
    
    n_clusters = 6
    gmm = GaussianMixture(n_components=n_clusters, covariance_type='diag', random_state=42, n_init=5)
    gmm.fit(Z_dev_scaled)
    
    dev_cluster_preds = gmm.predict(Z_dev_scaled)
    all_cluster_preds = gmm.predict(Z_all_scaled)
    all_cluster_probs = gmm.predict_proba(Z_all_scaled)
    
    # 3. Analyze Centroids to Name Clusters Interpretably
    means = scaler.inverse_transform(gmm.means_)
    feature_names = Z_df.columns.tolist()
    
    cluster_names = {}
    for k in range(n_clusters):
        c_mean = means[k]
        # Identify dominant feature
        if abs(c_mean[3]) > 1.0 or abs(c_mean[1]) > 1.0: # high delta_E_elec or polar edges
            c_name = f"Cluster {k}: Electrostatic Rewiring"
        elif abs(c_mean[5]) > 0.5: # high delta_E_hb
            c_name = f"Cluster {k}: H-Bond Disruption"
        elif abs(c_mean[4]) > 0.8 or abs(c_mean[10]) > 0.05: # high delta_E_vdw or packing
            c_name = f"Cluster {k}: Packing / Cavity Transition"
        elif abs(c_mean[7]) > 0.8 or abs(c_mean[8]) > 0.2: # high DNA roll or groove
            c_name = f"Cluster {k}: DNA Groove Deformation"
        elif abs(c_mean[9]) > 0.05 or abs(c_mean[6]) > 0.5: # high SASA or solv
            c_name = f"Cluster {k}: Solvent Exposure Shift"
        else:
            c_name = f"Cluster {k}: Neutral / Mixed Mechanism"
        cluster_names[k] = c_name
        
    print("\n  DISCOVERED BIOPHYSICAL MECHANISM CLUSTERS:")
    for k, cname in cluster_names.items():
        cnt = np.sum(all_cluster_preds == k)
        print(f"    {cname:45s}: {cnt:5d} ({cnt/len(all_cluster_preds)*100:5.1f}%)")
        
    # 4. Save Cluster Table
    records = []
    for i in range(len(df_trans)):
        trow = df_trans.iloc[i]
        c_id = int(all_cluster_preds[i])
        c_name = cluster_names[c_id]
        c_conf = float(np.max(all_cluster_probs[i]))
        
        rec = {
            "split": trow['split'],
            "entry_idx": trow['entry_idx'],
            "mutation_key": trow['mutation_key'],
            "complex_id": trow['complex_id'],
            "discovered_cluster_id": c_id,
            "discovered_mechanism_name": c_name,
            "mechanism_confidence": c_conf
        }
        for k in range(n_clusters):
            rec[f"prob_cluster_{k}"] = float(all_cluster_probs[i, k])
            
        records.append(rec)
        
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_MECHANISM_CLUSTERS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"\n  Saved {out_csv}")

if __name__ == '__main__':
    main()
