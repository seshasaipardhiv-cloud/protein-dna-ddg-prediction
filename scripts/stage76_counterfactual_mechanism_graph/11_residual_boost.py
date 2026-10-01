"""
Stage 76 - Script 11: Stage 75 Residual Boost with Cross-Complex Invariance (Axis D)
Constructs a residual booster predicting:
  e_75 = y - Stage75
using features unexploited by Stage 75:
  1. Graph topology deltas (degree, weighted degree, clustering, betweenness, density)
  2. Graph causal bottlenecks (core, DNA, interface, core DNA disruption, composite)
  3. Counterfactual mechanism attributions (charge, DNA, H-bond, stability)
Trained strictly under complete-complex GroupKFold with invariant regularized Ridge (alpha=500.0)
to guarantee zero complex memorization.
Outputs:
  results/stage76/STAGE76_RESIDUAL_BOOST.csv
  results/stage76/stage76_residual_boost_dev.parquet
  results/stage76/stage76_residual_boost_bench.parquet
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

BOOST_FEATURE_NAMES = [
    'delta_degree', 'delta_weighted_degree', 'delta_clustering',
    'delta_betweenness', 'delta_network_density', 'core_bottleneck',
    'dna_bottleneck', 'interface_bottleneck', 'core_dna_disruption',
    'composite_bottleneck', 'delta_c_charge', 'delta_c_dna',
    'delta_c_hbond', 'counterfactual_stability'
]

def extract_boost_matrix(g_delta, g_bott, cf):
    X = np.column_stack([
        g_delta['delta_degree'].values,
        g_delta['delta_weighted_degree'].values,
        g_delta['delta_clustering'].values,
        g_delta['delta_betweenness'].values,
        g_delta['delta_network_density'].values,
        g_bott['core_bottleneck'].values,
        g_bott['dna_bottleneck'].values,
        g_bott['interface_bottleneck'].values,
        g_bott['core_dna_disruption'].values,
        g_bott['composite_bottleneck'].values,
        cf['delta_c_charge'].values,
        cf['delta_c_dna'].values,
        cf['delta_c_hbond'].values,
        cf['counterfactual_stability'].values
    ])
    return X

def main():
    print("=== Stage 76 - Step 11: Stage 75 Residual Boost with Cross-Complex Invariance ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Datasets
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_s75 = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof_s75['y_true'].values - df_oof_s75['y_stage75'].values
    groups_dev = df_oof_s75['complex_id'].values
    
    g_delta_dev = pd.read_parquet("results/stage76/stage76_graph_delta_dev.parquet")
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    cf_dev = pd.read_parquet("results/stage76/stage76_counterfactual_dev.parquet")
    
    X_dev = extract_boost_matrix(g_delta_dev, g_bott_dev, cf_dev)
    
    # 2. Complete-Complex GroupKFold OOF Prediction on Dev
    gkf = GroupKFold(n_splits=5)
    boost_oof_dev = np.zeros(len(e75_dev))
    
    alpha = 500.0
    for tr, val in gkf.split(X_dev, e75_dev, groups_dev):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_dev[tr])
        X_val = scaler.transform(X_dev[val])
        
        reg = Ridge(alpha=alpha, random_state=42)
        reg.fit(X_tr, e75_dev[tr])
        boost_oof_dev[val] = reg.predict(X_val)
        
    dsse_dev = np.sum((e75_dev - boost_oof_dev)**2) - np.sum(e75_dev**2)
    print(f"  Dev Complete-Complex OOF Residual Boost dSSE: {dsse_dev:.4f}")
    
    # Save Dev parquet
    df_boost_dev = pd.DataFrame({
        "mutation_id": [f"dev_{i}" for i in range(len(e75_dev))],
        "complex_id": groups_dev,
        "residual_s75": e75_dev,
        "e_boost_pred": boost_oof_dev
    })
    df_boost_dev.to_parquet("results/stage76/stage76_residual_boost_dev.parquet", index=False)
    
    # 3. Fit on Full Dev and Predict on Benchmark
    scaler_full = StandardScaler()
    X_dev_scaled = scaler_full.fit_transform(X_dev)
    reg_full = Ridge(alpha=alpha, random_state=42)
    reg_full.fit(X_dev_scaled, e75_dev)
    
    # Benchmark
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    g_delta_bm = pd.read_parquet("results/stage76/stage76_graph_delta_bench.parquet")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    cf_bm = pd.read_parquet("results/stage76/stage76_counterfactual_bench.parquet")
    
    X_bm = extract_boost_matrix(g_delta_bm, g_bott_bm, cf_bm)
    X_bm_scaled = scaler_full.transform(X_bm)
    boost_bm = reg_full.predict(X_bm_scaled)
    
    df_boost_bm = pd.DataFrame({
        "mutation_id": df_s75['mutation_id'].values,
        "complex_id": df_s75['complex_id'].values,
        "wild_type": df_s75['wild_type'].values,
        "mutant": df_s75['mutant'].values,
        "e_boost_pred": boost_bm
    })
    df_boost_bm.to_parquet("results/stage76/stage76_residual_boost_bench.parquet", index=False)
    
    # 4. Save STAGE76_RESIDUAL_BOOST.csv
    out_csv = "results/stage76/STAGE76_RESIDUAL_BOOST.csv"
    df_boost_bm.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_RESIDUAL_BOOST.csv ({len(df_boost_bm)} rows)")

if __name__ == "__main__":
    main()
