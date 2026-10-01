"""
Stage 76 - Script 12: Low-Rank Interaction Tensor Factorization (Axis D)
Models second-order nonlinear interactions between mutation operator features (u)
and network bottleneck features (v):
  T_ij = u_i * v_j (25 pairwise cross terms)
Compares low-rank factorizations (ranks 2, 4, 8, 16) under complete-complex GroupKFold.
Selects optimal rank strictly from development validation.
Outputs:
  results/stage76/stage76_interaction_tensor.npz
  results/stage76/stage76_interaction_tensor_metrics.json
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def build_operator_bottleneck_tensors(df_feat, g_bott):
    u = np.column_stack([
        df_feat['delta_charge'].fillna(0.0).values,
        df_feat['delta_volume'].fillna(0.0).values / 50.0,
        df_feat['hb_lost'].fillna(0.0).values,
        df_feat['is_hb_disrupted'].fillna(0.0).values,
        df_feat['delta_elec_energy'].fillna(0.0).values / 50.0
    ])
    
    v = np.column_stack([
        g_bott['burial_score'].values,
        g_bott['dna_proximity'].values,
        g_bott['core_bottleneck'].values,
        g_bott['dna_bottleneck'].values,
        g_bott['interface_bottleneck'].values
    ])
    
    N = len(u)
    T = np.zeros((N, 25), dtype=np.float32)
    for k in range(N):
        T[k] = np.outer(u[k], v[k]).flatten()
        
    return T

def main():
    print("=== Stage 76 - Step 12: Low-Rank Interaction Tensor Factorization ===")
    os.makedirs("results/stage76", exist_ok=True)
    
    # 1. Load Dev Datasets
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage75/STAGE75_OOF_PREDICTIONS.csv")
    e75_dev = df_oof['y_true'].values - df_oof['y_stage75'].values
    groups_dev = df_oof['complex_id'].values
    g_bott_dev = pd.read_parquet("results/stage76/stage76_graph_bottleneck_dev.parquet")
    
    T_dev = build_operator_bottleneck_tensors(df_dev, g_bott_dev)
    
    # 2. Compare Factorization Ranks under GroupKFold
    gkf = GroupKFold(n_splits=5)
    ranks = [2, 4, 8, 16]
    rank_results = {}
    best_rank = 8
    best_dsse = 999.0
    best_pred_oof = None
    
    print("\n  Evaluating Tensor Factorization Ranks under Complete-Complex GroupKFold:")
    print(f"  {'Rank':<6} | {'Dev dSSE':>12} | {'Selected':>10}")
    print("  " + "-"*35)
    
    for rank in ranks:
        pred_oof = np.zeros(len(e75_dev))
        for tr, val in gkf.split(T_dev, e75_dev, groups_dev):
            scaler = StandardScaler()
            T_tr = scaler.fit_transform(T_dev[tr])
            T_val = scaler.transform(T_dev[val])
            
            svd = TruncatedSVD(n_components=rank, random_state=42)
            Z_tr = svd.fit_transform(T_tr)
            Z_val = svd.transform(T_val)
            
            reg = Ridge(alpha=300.0, random_state=42)
            reg.fit(Z_tr, e75_dev[tr])
            pred_oof[val] = reg.predict(Z_val)
            
        dsse = float(np.sum((e75_dev - pred_oof)**2) - np.sum(e75_dev**2))
        rank_results[str(rank)] = {"dsse": dsse}
        
        is_best = dsse < best_dsse
        if is_best:
            best_dsse = dsse
            best_rank = rank
            best_pred_oof = pred_oof
            
        print(f"  {rank:<6d} | {dsse:>+12.4f} | {'*' if is_best else ''}")
        
    print(f"\n  Optimal Tensor Rank: {best_rank} (Dev dSSE = {best_dsse:+.4f})")
    
    # 3. Fit Optimal Rank on Full Dev and Predict on Benchmark
    scaler_full = StandardScaler()
    T_dev_scaled = scaler_full.fit_transform(T_dev)
    svd_full = TruncatedSVD(n_components=best_rank, random_state=42)
    Z_dev_full = svd_full.fit_transform(T_dev_scaled)
    reg_full = Ridge(alpha=300.0, random_state=42)
    reg_full.fit(Z_dev_full, e75_dev)
    
    # Benchmark
    df_bench = pd.read_parquet("results/stage42/pda_features_bench.parquet")
    g_bott_bm = pd.read_parquet("results/stage76/stage76_graph_bottleneck_bench.parquet")
    T_bm = build_operator_bottleneck_tensors(df_bench, g_bott_bm)
    T_bm_scaled = scaler_full.transform(T_bm)
    Z_bm_full = svd_full.transform(T_bm_scaled)
    pred_bm = reg_full.predict(Z_bm_full)
    
    # Save npz
    out_npz = "results/stage76/stage76_interaction_tensor.npz"
    np.savez_compressed(
        out_npz,
        pred_tensor_dev=best_pred_oof,
        pred_tensor_bench=pred_bm,
        Z_dev=Z_dev_full,
        Z_bench=Z_bm_full,
        best_rank=best_rank,
        singular_values=svd_full.singular_values_
    )
    print(f"  Saved interaction tensor arrays to {out_npz}")
    
    # Save metrics json
    out_json = "results/stage76/stage76_interaction_tensor_metrics.json"
    with open(out_json, "w") as f:
        json.dump({
            "stage": 76,
            "optimal_rank": best_rank,
            "best_dsse": best_dsse,
            "rank_evaluations": rank_results
        }, f, indent=2)
    print(f"  Saved tensor metrics to {out_json}")

if __name__ == "__main__":
    main()
