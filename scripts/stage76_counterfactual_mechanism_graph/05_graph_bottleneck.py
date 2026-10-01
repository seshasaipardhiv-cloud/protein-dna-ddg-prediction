"""
Stage 76 - Script 05: Graph-Causal Bottleneck Score Computation (Axis A)
Calculates explicit graph-causal bottleneck metrics:
  - importance = edge importance * mutation perturbation * network connectivity
Features:
  1. burial_score: Exponential core interface burial (exp(-wt_sasa / 150))
  2. dna_proximity: Distance-calibrated DNA interface factor
  3. core_bottleneck: Deep core interaction disruption
  4. dna_bottleneck: Direct protein-DNA interface perturbation
  5. interface_bottleneck: Interface contact network rearrangement
  6. hbond_bottleneck: Disruption of critical structural H-bonds
  7. core_dna_disruption: Asymmetric donor/charge loss in buried DNA contact
  8. network_propagation: First- and second-order propagation capacity
  9. composite_bottleneck: Unified causal bottleneck score
  10. is_bottleneck_candidate: Indicator of high-impact event (top 10% Dev threshold)
Outputs:
  results/stage76/STAGE76_GRAPH_BOTTLENECK.csv
  results/stage76/stage76_graph_bottleneck_dev.parquet
  results/stage76/stage76_graph_bottleneck_bench.parquet
"""
import os
import numpy as np
import pandas as pd

def compute_bottleneck_features(df):
    X = pd.DataFrame(index=df.index)
    
    # 1. Physical primitives
    sasa = df['wt_sasa'].fillna(200.0).values
    min_dna = np.clip(df['min_dna_distance'].fillna(5.0).values, 1.0, 10.0)
    distal = df['is_distal'].fillna(0.0).values
    density = np.clip(df['contact_density'].fillna(0.0).values / 5.0, 0.0, 2.0)
    total_contacts = np.clip(df['total_contacts'].fillna(0.0).values / 10.0, 0.0, 5.0)
    
    d_charge = df['delta_charge'].fillna(0.0).values
    d_vol = df['delta_volume'].fillna(0.0).values
    d_donors = df['delta_donors'].fillna(0.0).values
    hb_lost = df['hb_lost'].fillna(0.0).values
    hb_tot = df['hb_total'].fillna(0.0).values
    is_hb_dis = df['is_hb_disrupted'].fillna(0.0).values
    d_iface = np.clip(df['delta_interface_contacts'].fillna(0.0).values / 20.0, -2.0, 2.0)
    
    # 2. Bottleneck components
    burial_score = np.exp(-sasa / 150.0)
    dna_proximity = 1.0 / min_dna
    
    core_bottleneck = burial_score * (np.abs(d_charge) + np.abs(d_vol) / 50.0 + hb_lost + is_hb_dis)
    dna_bottleneck = dna_proximity * (1.0 - distal) * (np.abs(d_charge) + hb_lost + 0.1)
    iface_bottleneck = density * (1.0 - distal) * (1.0 + np.abs(d_iface))
    hbond_bottleneck = is_hb_dis * (hb_lost + 0.5) * ((hb_tot + 1.0) / (density * 5.0 + 1.0))
    core_dna_disruption = burial_score * dna_proximity * (np.maximum(0.0, -d_donors) + np.maximum(0.0, -d_charge))
    net_propagation = (core_bottleneck + dna_bottleneck) * np.clip(total_contacts, 0.1, 5.0)
    
    composite_bottleneck = 0.35 * core_bottleneck + 0.30 * dna_bottleneck + \
                           0.20 * iface_bottleneck + 0.15 * core_dna_disruption
                           
    X['burial_score'] = burial_score
    X['dna_proximity'] = dna_proximity
    X['core_bottleneck'] = core_bottleneck
    X['dna_bottleneck'] = dna_bottleneck
    X['interface_bottleneck'] = iface_bottleneck
    X['hbond_bottleneck'] = hbond_bottleneck
    X['core_dna_disruption'] = core_dna_disruption
    X['network_propagation'] = net_propagation
    X['composite_bottleneck'] = composite_bottleneck
    
    return X

def main():
    print("=== Stage 76 - Step 05: Graph-Causal Bottleneck Score Computation ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Compute Dev bottleneck features
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    X_dev = compute_bottleneck_features(df_dev)
    
    # Dev 90th percentile threshold for bottleneck candidate
    th_p90 = float(np.percentile(X_dev['composite_bottleneck'].values, 90))
    X_dev['is_bottleneck_candidate'] = (X_dev['composite_bottleneck'].values >= th_p90).astype(int)
    
    X_dev['complex_id'] = df_dev['complex_id'].values
    X_dev['mutation_id'] = [f"dev_{i}" for i in range(len(df_dev))]
    X_dev.to_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet", index=False)
    print(f"  Dev Bottleneck features: N={len(X_dev)}, Candidates (p90={th_p90:.4f}): {X_dev['is_bottleneck_candidate'].sum()}")
    
    # 2. Compute Benchmark bottleneck features (strictly using Dev threshold)
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    X_bench = compute_bottleneck_features(df_bench)
    X_bench['is_bottleneck_candidate'] = (X_bench['composite_bottleneck'].values >= th_p90).astype(int)
    
    X_bench['complex_id'] = df_s75['complex_id'].values
    X_bench['mutation_id'] = df_s75['mutation_id'].values
    X_bench.to_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet", index=False)
    print(f"  Benchmark Bottleneck features: N={len(X_bench)}, Candidates: {X_bench['is_bottleneck_candidate'].sum()}")
    
    # 3. Save STAGE76_GRAPH_BOTTLENECK.csv
    df_out = X_bench.copy()
    df_out.insert(0, "wild_type", df_s75['wild_type'].values)
    df_out.insert(1, "mutant", df_s75['mutant'].values)
    out_csv = "results/stage76/STAGE76_GRAPH_BOTTLENECK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_GRAPH_BOTTLENECK.csv ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
