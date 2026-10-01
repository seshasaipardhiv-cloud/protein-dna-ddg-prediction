"""
Stage 76 - Script 07: Extreme-Tail Causal Transport Models (Axis B)
Formulates extreme-tail residual prediction as a two-part causal model:
  Part 1: P(extreme | x) for |e_75| >= 2.0 kcal/mol (regularized logistic model with Platt scaling)
  Part 2: E[e | extreme, x] (expected signed extreme residual via tail-focused Ridge regression)
  Part 3: Extreme uncertainty sigma_ext(x)
The raw extreme correction is:
  c_ext_raw = P(extreme | x) * E[e | extreme, x]
Gated by graph bottleneck confidence:
  c_ext = c_ext_raw * confidence_bottleneck(x)
Evaluated strictly under complete-complex GroupKFold on Development.
Outputs:
  results/stage76/STAGE76_EXTREME_TRANSPORT.csv
  results/stage76/stage76_extreme_transport_dev.parquet
  results/stage76/stage76_extreme_transport_bench.parquet
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

def extract_extreme_features(df_feat, g_bott, g_delta):
    # Features for P(extreme)
    X_prob = np.column_stack([
        g_bott['burial_score'].values,
        g_bott['dna_proximity'].values,
        g_bott['core_bottleneck'].values,
        g_bott['dna_bottleneck'].values,
        g_bott['core_dna_disruption'].values,
        g_bott['composite_bottleneck'].values,
        g_delta['delta_degree'].values,
        g_delta['connectivity_loss'].values,
        g_delta['elec_edges_changed'].values,
        g_delta['packing_edges_changed'].values
    ])
    
    # Features for E[e | extreme]
    X_sign = np.column_stack([
        df_feat['sc_donors_wt'].fillna(0.0).values,
        df_feat['delta_donors'].fillna(0.0).values,
        df_feat['delta_charge'].fillna(0.0).values,
        df_feat['wt_charge'].fillna(0.0).values,
        df_feat['hb_total'].fillna(0.0).values,
        g_bott['core_dna_disruption'].values,
        g_bott['burial_score'].values,
        g_bott['dna_proximity'].values,
        g_delta['delta_degree'].values,
        g_delta['path_to_dna_change'].values
    ])
    
    return X_prob, X_sign

def main():
    print("=== Stage 76 - Step 07: Extreme-Tail Causal Transport Models ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Development Datasets
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof_s75 = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof_s75['y_true'].values - df_oof_s75['y_stage75'].values
    groups_dev = df_oof_s75['complex_id'].values
    
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    g_delta_dev = pd.read_parquet("results/stage76/stage76_graph_delta_dev.parquet")
    
    X_prob_dev, X_sign_dev = extract_extreme_features(df_dev, g_bott_dev, g_delta_dev)
    y_extreme_dev = (np.abs(e75_dev) >= 2.0).astype(int)
    
    # 2. Complete-Complex GroupKFold OOF Estimation on Dev
    gkf = GroupKFold(n_splits=5)
    p_ext_oof = np.zeros(len(e75_dev))
    e_ext_oof = np.zeros(len(e75_dev))
    unc_ext_oof = np.zeros(len(e75_dev))
    
    for tr_idx, val_idx in gkf.split(X_prob_dev, y_extreme_dev, groups_dev):
        scaler_p = StandardScaler()
        X_p_tr = scaler_p.fit_transform(X_prob_dev[tr_idx])
        X_p_val = scaler_p.transform(X_prob_dev[val_idx])
        
        clf = LogisticRegression(class_weight='balanced', C=0.2, max_iter=1000, random_state=42)
        clf.fit(X_p_tr, y_extreme_dev[tr_idx])
        p_ext_oof[val_idx] = clf.predict_proba(X_p_val)[:, 1]
        
        # Regressor trained on tail samples (|e| >= 1.5)
        scaler_s = StandardScaler()
        tail_tr = tr_idx[np.abs(e75_dev[tr_idx]) >= 1.5]
        X_s_tr = scaler_s.fit_transform(X_sign_dev[tail_tr])
        X_s_val = scaler_s.transform(X_sign_dev[val_idx])
        
        reg = Ridge(alpha=100.0, random_state=42)
        reg.fit(X_s_tr, e75_dev[tail_tr])
        e_pred = reg.predict(X_s_val)
        e_ext_oof[val_idx] = e_pred
        
        # Uncertainty is residual std on tail
        res_tr = e75_dev[tail_tr] - reg.predict(X_s_tr)
        unc_ext_oof[val_idx] = np.std(res_tr)
        
    b_conf_dev = np.clip(g_bott_dev['composite_bottleneck'].values / 1.25, 0.0, 1.0)
    c_ext_raw_dev = p_ext_oof * e_ext_oof
    c_ext_gated_dev = c_ext_raw_dev * b_conf_dev
    
    # Save Dev parquet
    df_ext_dev = pd.DataFrame({
        "mutation_id": [f"dev_{i}" for i in range(len(e75_dev))],
        "complex_id": groups_dev,
        "p_extreme": p_ext_oof,
        "e_extreme_pred": e_ext_oof,
        "extreme_uncertainty": unc_ext_oof,
        "c_extreme_raw": c_ext_raw_dev,
        "c_extreme_gated": c_ext_gated_dev
    })
    df_ext_dev.to_parquet("results/stage76/stage76_extreme_transport_dev.parquet", index=False)
    print(f"  Dev Extreme Transport computed: Mean P(ext)={np.mean(p_ext_oof):.4f}, Mean raw corr={np.mean(c_ext_raw_dev):.4f}")
    
    # 3. Train Full Model on Dev and Predict on Benchmark
    scaler_p_full = StandardScaler()
    X_p_full = scaler_p_full.fit_transform(X_prob_dev)
    clf_full = LogisticRegression(class_weight='balanced', C=0.2, max_iter=1000, random_state=42)
    clf_full.fit(X_p_full, y_extreme_dev)
    
    scaler_s_full = StandardScaler()
    tail_full = np.abs(e75_dev) >= 1.5
    X_s_full = scaler_s_full.fit_transform(X_sign_dev[tail_full])
    reg_full = Ridge(alpha=100.0, random_state=42)
    reg_full.fit(X_s_full, e75_dev[tail_full])
    std_tail_full = float(np.std(e75_dev[tail_full] - reg_full.predict(X_s_full)))
    
    # Benchmark prediction
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    df_s75 = pd.read_csv("results/stage75/STAGE75_PREDICTIONS.csv")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    g_delta_bm = pd.read_parquet("results/stage76/stage76_graph_delta_bench.parquet")
    
    X_prob_bm, X_sign_bm = extract_extreme_features(df_bench, g_bott_bm, g_delta_bm)
    X_p_bm_scaled = scaler_p_full.transform(X_prob_bm)
    X_s_bm_scaled = scaler_s_full.transform(X_sign_bm)
    
    p_ext_bm = clf_full.predict_proba(X_p_bm_scaled)[:, 1]
    e_ext_bm = reg_full.predict(X_s_bm_scaled)
    b_conf_bm = np.clip(g_bott_bm['composite_bottleneck'].values / 1.25, 0.0, 1.0)
    c_ext_raw_bm = p_ext_bm * e_ext_bm
    c_ext_gated_bm = c_ext_raw_bm * b_conf_bm
    
    df_ext_bm = pd.DataFrame({
        "mutation_id": df_s75['mutation_id'].values,
        "complex_id": df_s75['complex_id'].values,
        "p_extreme": p_ext_bm,
        "e_extreme_pred": e_ext_bm,
        "extreme_uncertainty": np.full(len(p_ext_bm), std_tail_full),
        "c_extreme_raw": c_ext_raw_bm,
        "c_extreme_gated": c_ext_gated_bm
    })
    df_ext_bm.to_parquet("results/stage76/stage76_extreme_transport_bench.parquet", index=False)
    
    # 4. Save STAGE76_EXTREME_TRANSPORT.csv
    df_out = df_ext_bm.copy()
    df_out.insert(2, "wild_type", df_s75['wild_type'].values)
    df_out.insert(3, "mutant", df_s75['mutant'].values)
    out_csv = "results/stage76/STAGE76_EXTREME_TRANSPORT.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE76_EXTREME_TRANSPORT.csv ({len(df_out)} rows)")

if __name__ == "__main__":
    main()
