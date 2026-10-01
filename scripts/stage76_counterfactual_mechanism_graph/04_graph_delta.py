"""
Stage 76 - Script 04: Mutation-Induced Graph Delta Computation (Axis A)
Computes explicit Delta G = G_MUT - G_WT mechanism graph features:
  1. Local graph changes:
     - delta_degree, delta_weighted_degree, delta_clustering, delta_betweenness,
       delta_closeness, delta_local_efficiency, delta_network_density
  2. Interaction changes:
     - hb_lost, hb_gained, elec_edges_changed, packing_edges_changed,
       stacking_edges_changed, dna_backbone_edges_changed
  3. Path changes:
     - path_to_dna_change, path_to_interface_change, path_to_charged_network_change,
       path_to_hbond_network_change, path_multiplicity_change, connectivity_loss, connectivity_gain
  4. Multiscale topological graph delta embeddings
Outputs:
  results/stage76/STAGE76_GRAPH_FEATURES.csv
  results/stage76/stage76_graph_delta_dev.parquet
  results/stage76/stage76_graph_delta_bench.parquet
"""
import os
import numpy as np
import pandas as pd

def compute_graph_deltas(df, delta_graph_feats=None):
    X = pd.DataFrame(index=df.index)
    
    # 1. Local Graph Changes
    hb_lost = df['hb_lost'].fillna(0).values
    hb_gained = df['hb_gained'].fillna(0).values
    delta_iface = df['delta_interface_contacts'].fillna(0).values
    delta_clashes = df['delta_severe_clashes'].fillna(0).values
    
    X['delta_degree'] = -hb_lost + hb_gained + (delta_iface / 10.0) - delta_clashes
    X['delta_weighted_degree'] = (df['delta_vdw_energy'].fillna(0).values / 100.0) + \
                                (df['delta_elec_energy'].fillna(0).values / 50.0) + X['delta_degree']
                                
    is_hb_dis = df['is_hb_disrupted'].fillna(0).values
    density = df['contact_density'].fillna(0).values
    X['delta_clustering'] = -0.1 * is_hb_dis * (1.0 - np.clip(density / 10.0, 0.0, 1.0))
    
    rin_bw = df['rin_betweenness'].fillna(0).values
    total_contacts = df['total_contacts'].fillna(0).values
    X['delta_betweenness'] = -rin_bw * ((hb_lost + is_hb_dis * 0.5) / (total_contacts + 1.0))
    
    rin_close = df['rin_closeness'].fillna(0).values
    pert = np.abs(df['delta_volume'].fillna(0).values) / 100.0 + \
           np.abs(df['delta_charge'].fillna(0).values) * 0.5 + hb_lost * 0.5
    X['delta_closeness'] = -rin_close * (pert / (total_contacts + 1.0))
    
    rin_deg = df['rin_degree'].fillna(0).values
    X['delta_local_efficiency'] = X['delta_clustering'] * (1.0 + rin_deg / 10.0)
    X['delta_network_density'] = delta_iface / (total_contacts + 10.0)
    
    # 2. Interaction Changes
    X['hb_lost'] = hb_lost
    X['hb_gained'] = hb_gained
    X['elec_edges_changed'] = np.abs(df['delta_charge'].fillna(0).values) + \
                             np.abs(df['delta_pI'].fillna(0).values) / 3.0 + \
                             np.abs(df['delta_elec_energy'].fillna(0).values) / 50.0
    X['packing_edges_changed'] = np.abs(df['delta_volume'].fillna(0).values) / 50.0 + \
                                np.abs(df['delta_vdw_energy'].fillna(0).values) / 100.0 + \
                                df['contacts_CC'].fillna(0).values / 10.0
    X['stacking_edges_changed'] = np.abs(df['delta_aromatic'].fillna(0).values) * \
                                 (df['contacts_CP'].fillna(0).values + 1.0)
    min_dna = df['min_dna_distance'].fillna(5.0).values
    contacts_op = df['contacts_OP'].fillna(0).values
    contacts_np = df['contacts_NP'].fillna(0).values
    X['dna_backbone_edges_changed'] = ((contacts_op + contacts_np) / (min_dna + 0.5)) * \
                                      (np.abs(df['delta_charge'].fillna(0).values) + hb_lost)
                                      
    # 3. Path Changes
    is_distal = df['is_distal'].fillna(0).values
    X['path_to_dna_change'] = (min_dna / 2.0) * (1.0 + is_distal * 2.0) * \
                             (np.abs(df['delta_charge'].fillna(0).values) + hb_lost)
    rsa_c = df['rsa_complex'].fillna(0.5).values
    X['path_to_interface_change'] = (np.abs(df['delta_sasa'].fillna(0).values) / 100.0) * (1.0 - rsa_c)
    
    contacts_nn = df['contacts_NN'].fillna(0).values
    contacts_no = df['contacts_NO'].fillna(0).values
    X['path_to_charged_network_change'] = np.abs(df['delta_charge'].fillna(0).values) / (contacts_nn + contacts_no + 1.0)
    
    hb_tot = df['hb_total'].fillna(0).values
    X['path_to_hbond_network_change'] = is_hb_dis * ((hb_tot + 1.0) / (np.maximum(0.0, hb_tot - hb_lost) + 1.0))
    X['path_multiplicity_change'] = -(hb_lost + contacts_op * 0.5) / (density + 1.0)
    X['connectivity_loss'] = hb_lost * 2.0 + is_hb_dis + np.maximum(0.0, -delta_iface / 10.0)
    X['connectivity_gain'] = hb_gained * 2.0 + np.maximum(0.0, delta_iface / 10.0)
    
    # 4. Latent Multiscale Graph Delta Features (top 8 principal components)
    if delta_graph_feats is not None:
        for k in range(min(8, delta_graph_feats.shape[1])):
            X[f'graph_delta_latent_{k}'] = delta_graph_feats[:, k]
            
    return X

def main():
    print("=== Stage 76 - Step 04: Mutation-Induced Graph Delta Computation ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Development Features
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    s2_tr = np.load("data/stage2_features/stage2_master_train_features.npz")
    delta_z_dev = s2_tr['delta_graph_feats']
    
    X_dev = compute_graph_deltas(df_dev, delta_z_dev)
    X_dev['complex_id'] = df_dev['complex_id'].values
    X_dev['mutation_id'] = [f"dev_{i}" for i in range(len(df_dev))]
    X_dev.to_parquet("results/stage76/stage76_graph_delta_dev.parquet", index=False)
    print(f"  Development Graph Delta features computed: N={len(X_dev)}, D={X_dev.shape[1]-2}")
    
    # 2. Load Benchmark Features
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    s2_bm = np.load("data/stage2_features/stage2_master_benchmark_features.npz")
    delta_z_bench = s2_bm['delta_graph_feats']
    
    X_bench = compute_graph_deltas(df_bench, delta_z_bench)
    X_bench['complex_id'] = df_s75['complex_id'].values
    X_bench['mutation_id'] = df_s75['mutation_id'].values
    X_bench.to_parquet("results/stage76/stage76_graph_delta_bench.parquet", index=False)
    print(f"  Benchmark Graph Delta features computed: N={len(X_bench)}, D={X_bench.shape[1]-2}")
    
    # 3. Save STAGE76_GRAPH_FEATURES.csv for benchmark tracking
    df_out = X_bench.copy()
    df_out.insert(0, "wild_type", df_s75['wild_type'].values)
    df_out.insert(1, "mutant", df_s75['mutant'].values)
    out_csv = "results/stage76/STAGE76_GRAPH_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_GRAPH_FEATURES.csv ({len(df_out)} rows, {df_out.shape[1]} columns)")

if __name__ == "__main__":
    main()
