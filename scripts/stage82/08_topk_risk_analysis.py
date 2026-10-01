"""
Stage 82 - Script 08: Top-K Predicted Risk Simulation & Selective Correction Policy
Ranks mutations strictly by PredictedRisk(X) (NOT actual error) and simulates selective
correction across Top 1%, 2%, 5%, 10%, 20%, All, and Expected-Gain-Gated policies.
Enforces the strict inference constraint: selection score comes exclusively from PredictedRisk(X).
Outputs:
  results/stage82/STAGE82_TOPK_ANALYSIS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 82 - Step 08: Top-K Predicted Risk Simulation ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_sel = pd.read_csv("results/stage82/STAGE82_SELECTIVE_CORRECTIONS.csv")
    df_risk = pd.read_csv("results/stage82/STAGE82_ERROR_RISK.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Merge on development locked cohort
    df = pd.merge(df_sel, df_risk[['entry_idx', 'split', 'predicted_error_risk_se', 'risk_decile']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dyn[['entry_idx', 'split', 'is_locked_dev']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    df_locked = df[dev_locked_mask].copy().reset_index(drop=True)
    
    y_true = df_locked['y_target'].values
    y_base = df_locked['y_baseline'].values
    cand_c = df_locked['correction_magnitude_c'].values
    pred_risk = df_locked['predicted_error_risk_se'].values
    exp_gain = df_locked['expected_sse_gain'].values
    
    n_locked = len(df_locked)
    sse_base = float(np.sum((y_true - y_base) ** 2))
    mae_base = float(mean_absolute_error(y_true, y_base))
    rmse_base = float(np.sqrt(mean_squared_error(y_true, y_base)))
    
    # Sort strictly by PredictedRisk(X) descending (INFERENCE-SAFE)
    risk_rank = np.argsort(-pred_risk)
    
    policies = [
        ("No Correction (Baseline)", 0.0, "baseline"),
        ("Top 1% Predicted Risk", 0.01, "top_k"),
        ("Top 2% Predicted Risk", 0.02, "top_k"),
        ("Top 5% Predicted Risk", 0.05, "top_k"),
        ("Top 10% Predicted Risk", 0.10, "top_k"),
        ("Top 20% Predicted Risk", 0.20, "top_k"),
        ("All Mutations Corrected", 1.00, "all"),
        ("Expected SSE Gain Gated (tau=0.50)", 0.0, "gain_gated")
    ]
    
    results = []
    print("\n  " + "="*85)
    print("  TOP-K PREDICTED RISK SIMULATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*85)
    print(f"  {'Correction Policy':36s} | {'Count':5s} | {'SSE':8s} | {'Delta SSE':10s} | {'MAE':6s} | {'RMSE':6s}")
    print("  " + "-"*85)
    
    for name, frac, ptype in policies:
        pred_y = y_base.copy()
        
        if ptype == "baseline":
            k_count = 0
        elif ptype == "top_k":
            k = max(1, int(np.ceil(frac * n_locked)))
            k_indices = risk_rank[:k]
            pred_y[k_indices] = y_base[k_indices] + cand_c[k_indices]
            k_count = k
        elif ptype == "all":
            pred_y = y_base + cand_c
            k_count = n_locked
        elif ptype == "gain_gated":
            gated_indices = np.where(exp_gain >= 0.50)[0]
            pred_y[gated_indices] = y_base[gated_indices] + cand_c[gated_indices]
            k_count = len(gated_indices)
            
        sse_p = float(np.sum((y_true - pred_y) ** 2))
        mae_p = float(mean_absolute_error(y_true, pred_y))
        rmse_p = float(np.sqrt(mean_squared_error(y_true, pred_y)))
        delta_sse = sse_p - sse_base
        
        print(f"  {name:36s} | {k_count:5d} | {sse_p:8.2f} | {delta_sse:+10.2f} | {mae_p:6.4f} | {rmse_p:6.4f}")
        
        results.append({
            "policy_name": name,
            "policy_type": ptype,
            "fraction_selected": frac if ptype == "top_k" else (k_count / n_locked),
            "mutations_corrected": k_count,
            "realized_sse": sse_p,
            "delta_sse_vs_baseline": delta_sse,
            "realized_mae": mae_p,
            "realized_rmse": rmse_p
        })
        
    print("  " + "="*85 + "\n")
    
    df_res = pd.DataFrame(results)
    out_csv = "results/stage82/STAGE82_TOPK_ANALYSIS.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved Top-K Predicted Risk Simulation Table -> {out_csv}")

if __name__ == "__main__":
    main()
