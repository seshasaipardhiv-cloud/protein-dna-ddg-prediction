"""
Stage 83 - Script 10: Direct SSE Objective Fusion & Foundation Reassessment
Implements Parts 21, 22, 3:
  - Reassesses candidate foundations:
      * Base A: Stage 76 prediction
      * Base B: Stage 80 latent-target prediction
      * Base C: Stage 81 robust-core prediction
      * Base D: Mechanism Energy decomposition model
      * Base E: Pure Physical Law (structurally invariant)
      * Base F: Physical Analog Transfer model
  - Direct SSE Weight Optimization:
      min sum (y - sum w_j * p_j)^2 s.t. sum w_j = 1, w_j >= 0
  - Solved strictly inside nested complex folds (Split A)
Outputs:
  results/stage83/STAGE83_MODEL_COMPARISON.csv
  results/stage83/STAGE83_FUSION_WEIGHTS.json
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, mean_absolute_error

def fit_constrained_sse_weights(P_train, y_train):
    """
    Fits non-negative weights w summing to 1 minimizing SSE on training fold:
      min || y_train - P_train @ w ||^2
    """
    k = P_train.shape[1]
    
    def loss(w):
        pred = P_train @ w
        return np.sum((y_train - pred) ** 2)
        
    w0 = np.ones(k) / k
    bounds = [(0.0, 1.0) for _ in range(k)]
    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    
    res = minimize(loss, w0, method='SLSQP', bounds=bounds, constraints=constraints)
    if res.success:
        return res.x
    else:
        return w0

def main():
    print("=== Stage 83 - Step 10: Direct SSE Objective Fusion & Foundation Reassessment ===")
    os.makedirs("results/stage83", exist_ok=True)
    
    # 1. Load Data
    df_splits = pd.read_parquet("results/stage83/STAGE83_PROTOCOL_SPLITS.parquet")
    df_s80 = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    df_s81 = pd.read_csv("results/stage81/STAGE81_OOF_PREDICTIONS.csv")
    df_energy = pd.read_csv("results/stage83/STAGE83_MECHANISM_ENERGY.csv")
    df_oof = pd.read_csv("results/stage83/STAGE83_OOF_PREDICTIONS.csv")
    df_analog = pd.read_csv("results/stage83/STAGE83_ANALOG_TRANSFER.csv")
    
    # Filter to development
    df_dev = df_splits.copy()
    y_true = df_dev['y_target'].values
    
    # Build candidate prediction matrix on development
    base_a = df_dev['y_stage76'].values
    
    s80_map = dict(zip(df_s80['mutation_key'], df_s80['predicted_ddg_backbone']))
    base_b = np.array([s80_map.get(k, base_a[i]) for i, k in enumerate(df_dev['mutation_key'])])
    
    s81_map = dict(zip(df_s81['mutation_key'], df_s81['predicted_ddg_stage81']))
    base_c = np.array([s81_map.get(k, base_a[i]) for i, k in enumerate(df_dev['mutation_key'])])
    
    energy_dev = df_energy[df_energy['split'] == 'development'].reset_index(drop=True)
    energy_map = dict(zip(energy_dev['mutation_key'], energy_dev['pred_energy_model']))
    base_d = np.array([energy_map.get(k, 0.0) for k in df_dev['mutation_key']])
    
    oof_dev = df_oof[df_oof['split'] == 'development'].reset_index(drop=True)
    phys_map = dict(zip(oof_dev['mutation_key'], oof_dev['y_pred_physics']))
    base_e = np.array([phys_map.get(k, 0.0) for k in df_dev['mutation_key']])
    
    analog_dev = df_analog[df_analog['split'] == 'development'].reset_index(drop=True)
    analog_map = dict(zip(analog_dev['mutation_key'], analog_dev['analog_predicted_target']))
    base_f = np.array([analog_map.get(k, 0.0) for k in df_dev['mutation_key']])
    
    candidate_dict = {
        "Base A (Stage 76 Baseline)": base_a,
        "Base B (Stage 80 Latent-Target)": base_b,
        "Base C (Stage 81 Robust-Core)": base_c,
        "Base D (Mechanism Energy Model)": base_d,
        "Base E (Pure Physical Law)": base_e,
        "Base F (Physical Analog Model)": base_f
    }
    
    # 2. Individual Model Comparison on Development
    comparison_records = []
    print("\n  INDIVIDUAL FOUNDATION COMPARISON (DEVELOPMENT COHORT, N=2,146):")
    print("  " + "="*85)
    print(f"  {'Model':35s} | {'SSE':10s} | {'MAE':8s} | {'RMSE':8s} | {'Delta SSE vs S76':16s}")
    print("  " + "-"*85)
    
    sse_ref = float(np.sum((y_true - base_a) ** 2))
    
    for name, preds in candidate_dict.items():
        e = y_true - preds
        sse = float(np.sum(e ** 2))
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        d_sse = sse - sse_ref
        
        comparison_records.append({
            "model_name": name,
            "sse": sse,
            "mae": mae,
            "rmse": rmse,
            "delta_sse_vs_stage76": d_sse
        })
        print(f"  {name:35s} | {sse:10.2f} | {mae:8.4f} | {rmse:8.4f} | {d_sse:+16.2f}")
    print("  " + "="*85)
    
    # 3. Nested Cross-Complex Direct SSE Weight Optimization (Split A)
    P_matrix = np.column_stack([base_a, base_c, base_d, base_e, base_f])
    k_models = P_matrix.shape[1]
    model_names_subset = ["Base A (Stage 76)", "Base C (Stage 81)", "Base D (Energy)", "Base E (Physics)", "Base F (Analog)"]
    
    oof_fusion_preds = np.zeros(len(df_dev))
    fold_weights = []
    
    for f in range(5):
        val_idx = df_dev[df_dev['split_a_random_complex'] == f].index
        trn_idx = df_dev[df_dev['split_a_random_complex'] != f].index
        
        P_tr = P_matrix[trn_idx]
        y_tr = y_true[trn_idx]
        P_val = P_matrix[val_idx]
        
        w_f = fit_constrained_sse_weights(P_tr, y_tr)
        fold_weights.append(w_f)
        
        oof_fusion_preds[val_idx] = P_val @ w_f
        
    mean_weights = np.mean(fold_weights, axis=0)
    
    # Evaluate OOF Fusion Model
    e_fusion = y_true - oof_fusion_preds
    sse_fusion = float(np.sum(e_fusion ** 2))
    mae_fusion = float(np.mean(np.abs(e_fusion)))
    rmse_fusion = float(np.sqrt(np.mean(e_fusion ** 2)))
    d_sse_fusion = sse_fusion - sse_ref
    
    comparison_records.append({
        "model_name": "Stage 83 Direct SSE Optimal Fusion",
        "sse": sse_fusion,
        "mae": mae_fusion,
        "rmse": rmse_fusion,
        "delta_sse_vs_stage76": d_sse_fusion
    })
    
    print(f"\n  {'Stage 83 Direct SSE Optimal Fusion':35s} | {sse_fusion:10.2f} | {mae_fusion:8.4f} | {rmse_fusion:8.4f} | {d_sse_fusion:+16.2f}")
    print("  " + "="*85)
    print("  Optimal Fusion Ensemble Weights:")
    for m_name, w in zip(model_names_subset, mean_weights):
        print(f"    {m_name:22s}: {w:6.4f}")
        
    # Save comparison CSV
    df_comp = pd.DataFrame(comparison_records)
    out_csv = "results/stage83/STAGE83_MODEL_COMPARISON.csv"
    df_comp.to_csv(out_csv, index=False)
    
    # Save frozen weights JSON
    weights_dict = {
        "model_names": model_names_subset,
        "mean_weights": list(mean_weights),
        "fold_weights": [list(w) for w in fold_weights],
        "sse_fusion_dev": sse_fusion,
        "mae_fusion_dev": mae_fusion,
        "rmse_fusion_dev": rmse_fusion
    }
    with open("results/stage83/STAGE83_FUSION_WEIGHTS.json", "w") as f:
        json.dump(weights_dict, f, indent=2)
        
    print(f"  Saved comparison to {out_csv}")
    print("  Saved weights to results/stage83/STAGE83_FUSION_WEIGHTS.json")

if __name__ == '__main__':
    main()
