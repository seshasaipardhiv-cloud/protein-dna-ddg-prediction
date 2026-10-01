"""
Stage 76 - Script 08: Causal Counterfactual Mechanism Attribution (Axis B)
Evaluates candidate residual corrections under 6 physical counterfactual interventions:
  1. No charge: removes electrostatic perturbation
  2. No packing: removes volume and vdW steric clash effects
  3. No H-bond: removes hydrogen bond destruction and donor disruption
  4. No DNA: isolates mutation from DNA proximity
  5. No solvent: removes SASA and burial deltas
  6. No propagation: removes network graph propagation effects
Computes attribution contributions and the counterfactual stability score:
  stability = 1 / (1 + |c_orig - sum(delta_c_m)|)
Outputs:
  results/stage76/STAGE76_COUNTERFACTUAL_FIELD.csv
  results/stage76/stage76_counterfactual_dev.parquet
  results/stage76/stage76_counterfactual_bench.parquet
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    'delta_charge', 'delta_volume', 'delta_donors', 'hb_lost',
    'is_hb_disrupted', 'min_dna_distance', 'burial_score',
    'core_bottleneck', 'dna_bottleneck', 'interface_bottleneck',
    'core_dna_disruption', 'network_propagation', 'composite_bottleneck'
]

def assemble_features(df_feat, g_bott):
    X = np.column_stack([
        df_feat['delta_charge'].fillna(0.0).values,
        df_feat['delta_volume'].fillna(0.0).values,
        df_feat['delta_donors'].fillna(0.0).values,
        df_feat['hb_lost'].fillna(0.0).values,
        df_feat['is_hb_disrupted'].fillna(0.0).values,
        np.clip(df_feat['min_dna_distance'].fillna(5.0).values, 1.0, 10.0),
        g_bott['burial_score'].values,
        g_bott['core_bottleneck'].values,
        g_bott['dna_bottleneck'].values,
        g_bott['interface_bottleneck'].values,
        g_bott['core_dna_disruption'].values,
        g_bott['network_propagation'].values,
        g_bott['composite_bottleneck'].values
    ])
    return X

def compute_counterfactual_table(X_raw, reg, scaler):
    X_scaled = scaler.transform(X_raw)
    c_orig = reg.predict(X_scaled)
    
    # 1. No charge (idx 0)
    X_cf = X_raw.copy()
    X_cf[:, 0] = 0.0
    c_no_charge = reg.predict(scaler.transform(X_cf))
    delta_charge = c_orig - c_no_charge
    
    # 2. No packing (idx 1)
    X_cf = X_raw.copy()
    X_cf[:, 1] = 0.0
    c_no_packing = reg.predict(scaler.transform(X_cf))
    delta_packing = c_orig - c_no_packing
    
    # 3. No H-bond (idx 2, 3, 4)
    X_cf = X_raw.copy()
    X_cf[:, 2] = 0.0
    X_cf[:, 3] = 0.0
    X_cf[:, 4] = 0.0
    c_no_hbond = reg.predict(scaler.transform(X_cf))
    delta_hbond = c_orig - c_no_hbond
    
    # 4. No DNA (idx 5, 8, 10)
    X_cf = X_raw.copy()
    X_cf[:, 5] = 10.0
    X_cf[:, 8] = 0.0
    X_cf[:, 10] = 0.0
    c_no_dna = reg.predict(scaler.transform(X_cf))
    delta_dna = c_orig - c_no_dna
    
    # 5. No solvent (idx 6, 7)
    X_cf = X_raw.copy()
    X_cf[:, 6] = 0.0
    X_cf[:, 7] = 0.0
    c_no_solvent = reg.predict(scaler.transform(X_cf))
    delta_solvent = c_orig - c_no_solvent
    
    # 6. No propagation (idx 11, 12)
    X_cf = X_raw.copy()
    X_cf[:, 11] = 0.0
    X_cf[:, 12] = 0.0
    c_no_prop = reg.predict(scaler.transform(X_cf))
    delta_prop = c_orig - c_no_prop
    
    sum_attr = delta_charge + delta_packing + delta_hbond + delta_dna + delta_solvent + delta_prop
    attr_gap = np.abs(c_orig - sum_attr)
    stability = 1.0 / (1.0 + attr_gap)
    
    df_res = pd.DataFrame({
        "c_orig": c_orig,
        "delta_c_charge": delta_charge,
        "delta_c_packing": delta_packing,
        "delta_c_hbond": delta_hbond,
        "delta_c_dna": delta_dna,
        "delta_c_solvent": delta_solvent,
        "delta_c_propagation": delta_prop,
        "sum_attribution": sum_attr,
        "attribution_gap": attr_gap,
        "counterfactual_stability": stability
    })
    return df_res

def main():
    print("=== Stage 76 - Step 08: Causal Counterfactual Mechanism Attribution ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Features and Stage 75 residuals
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof['y_true'].values - df_oof['y_stage75'].values
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    
    X_dev_raw = assemble_features(df_dev, g_bott_dev)
    
    # Train robust reference attribution model on Dev
    scaler = StandardScaler()
    X_dev_scaled = scaler.fit_transform(X_dev_raw)
    reg = Ridge(alpha=200.0, random_state=42)
    reg.fit(X_dev_scaled, e75_dev)
    
    df_cf_dev = compute_counterfactual_table(X_dev_raw, reg, scaler)
    df_cf_dev['mutation_id'] = [f"dev_{i}" for i in range(len(df_dev))]
    df_cf_dev['complex_id'] = df_dev['complex_id'].values
    df_cf_dev.to_parquet("results/stage76/stage76_counterfactual_dev.parquet", index=False)
    print(f"  Dev Counterfactual Field computed: Mean stability={df_cf_dev['counterfactual_stability'].mean():.4f}")
    
    # 2. Benchmark Counterfactual Field
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    
    X_bm_raw = assemble_features(df_bench, g_bott_bm)
    df_cf_bm = compute_counterfactual_table(X_bm_raw, reg, scaler)
    df_cf_bm.insert(0, "mutation_id", df_s75['mutation_id'].values)
    df_cf_bm.insert(1, "complex_id", df_s75['complex_id'].values)
    df_cf_bm.insert(2, "wild_type", df_s75['wild_type'].values)
    df_cf_bm.insert(3, "mutant", df_s75['mutant'].values)
    df_cf_bm.to_parquet("results/stage76/stage76_counterfactual_bench.parquet", index=False)
    
    out_csv = "results/stage76/STAGE76_COUNTERFACTUAL_FIELD.csv"
    df_cf_bm.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_COUNTERFACTUAL_FIELD.csv ({len(df_cf_bm)} rows)")

if __name__ == "__main__":
    main()
