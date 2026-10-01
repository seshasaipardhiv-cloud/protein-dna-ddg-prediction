"""
Stage 82 - Script 10: Direct SSE-Optimal Constrained Ensemble & Model Frontier
Optimizes constrained non-negative ensemble weights:
  min_w sum (y - sum_j w_j p_j)^2  subject to sum_j w_j = 1, w_j >= 0
strictly on training complexes to minimize SSE directly.
Evaluates individual candidates and the optimal ensemble on the locked development cohort.
Outputs:
  results/stage82/STAGE82_MODEL_FRONTIER.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 82 - Step 10: Direct SSE-Optimal Constrained Ensemble ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load OOF Predictions
    df_oof = pd.read_csv("results/stage82/STAGE82_OOF_PREDICTIONS.csv")
    
    train_mask = (df_oof['is_locked_dev'] == 0)
    locked_mask = (df_oof['is_locked_dev'] == 1)
    
    df_tr = df_oof[train_mask].copy().reset_index(drop=True)
    df_locked = df_oof[locked_mask].copy().reset_index(drop=True)
    
    candidate_cols = [
        ('pred_stage76', 'Stage 76 Baseline'),
        ('pred_ridge_booster', 'Ridge Residual Booster'),
        ('pred_gb_booster', 'Gradient Boosting Booster'),
        ('pred_selective_gain', 'Selective Expected-Gain Gated')
    ]
    
    y_tr = df_tr['y_target'].values
    P_tr = np.column_stack([df_tr[col].values for col, _ in candidate_cols])
    
    y_locked = df_locked['y_target'].values
    P_locked = np.column_stack([df_locked[col].values for col, _ in candidate_cols])
    sst_locked = float(np.sum((y_locked - np.mean(y_locked)) ** 2))
    
    # 2. Optimize weights on Training Universe to minimize SSE directly:
    # min_w sum (y_tr - P_tr @ w)^2  subject to sum w_j = 1, w_j >= 0
    k_models = P_tr.shape[1]
    
    def obj_func(w):
        pred = np.dot(P_tr, w)
        return float(np.sum((y_tr - pred) ** 2))
        
    cons = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = [(0.0, 1.0) for _ in range(k_models)]
    init_w = np.ones(k_models) / k_models
    
    res = minimize(obj_func, init_w, method='SLSQP', bounds=bounds, constraints=cons)
    optimal_w = res.x
    
    print("\n  " + "="*70)
    print("  OPTIMAL CONSTRAINED SSE ENSEMBLE WEIGHTS (TRAINING UNIVERSE)")
    print("  " + "="*70)
    for i, (_, name) in enumerate(candidate_cols):
        print(f"    Weight on {name:32s}: {optimal_w[i]:.4f}")
    print("  " + "="*70 + "\n")
    
    # 3. Evaluate Individual Candidates and Optimal Ensemble on Locked Dev Cohort
    frontier_records = []
    
    print("  " + "="*85)
    print("  MODEL FRONTIER EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*85)
    print(f"  {'Model Name':35s} | {'SSE':8s} | {'Delta SSE':10s} | {'MAE':6s} | {'RMSE':6s} | {'Dev R2':7s}")
    print("  " + "-"*85)
    
    base_sse = float(np.sum((y_locked - df_locked['pred_stage76'].values) ** 2))
    base_mae = float(mean_absolute_error(y_locked, df_locked['pred_stage76'].values))
    base_rmse = float(np.sqrt(mean_squared_error(y_locked, df_locked['pred_stage76'].values)))
    
    for col, name in candidate_cols:
        pred = df_locked[col].values
        sse = float(np.sum((y_locked - pred) ** 2))
        mae = float(mean_absolute_error(y_locked, pred))
        rmse = float(np.sqrt(mean_squared_error(y_locked, pred)))
        r2 = float(1.0 - sse / sst_locked)
        delta_sse = sse - base_sse
        
        print(f"  {name:35s} | {sse:8.2f} | {delta_sse:+10.2f} | {mae:6.4f} | {rmse:6.4f} | {r2:7.4f}")
        
        frontier_records.append({
            "model_name": name,
            "is_ensemble": False,
            "weights": str([1.0 if c == col else 0.0 for c, _ in candidate_cols]),
            "fixed_dev_sse": sse,
            "delta_sse_vs_baseline": delta_sse,
            "fixed_dev_mae": mae,
            "fixed_dev_rmse": rmse,
            "dev_r2": r2
        })
        
    # Evaluate Optimal Ensemble
    pred_ens_locked = np.dot(P_locked, optimal_w)
    sse_ens = float(np.sum((y_locked - pred_ens_locked) ** 2))
    mae_ens = float(mean_absolute_error(y_locked, pred_ens_locked))
    rmse_ens = float(np.sqrt(mean_squared_error(y_locked, pred_ens_locked)))
    r2_ens = float(1.0 - sse_ens / sst_locked)
    delta_sse_ens = sse_ens - base_sse
    
    print(f"  {'Stage 82 Optimal SSE Ensemble':35s} | {sse_ens:8.2f} | {delta_sse_ens:+10.2f} | {mae_ens:6.4f} | {rmse_ens:6.4f} | {r2_ens:7.4f}")
    print("  " + "="*85 + "\n")
    
    frontier_records.append({
        "model_name": "Stage 82 Optimal SSE Ensemble",
        "is_ensemble": True,
        "weights": str([round(float(w), 4) for w in optimal_w]),
        "fixed_dev_sse": sse_ens,
        "delta_sse_vs_baseline": delta_sse_ens,
        "fixed_dev_mae": mae_ens,
        "fixed_dev_rmse": rmse_ens,
        "dev_r2": r2_ens
    })
    
    df_front = pd.DataFrame(frontier_records)
    out_csv = "results/stage82/STAGE82_MODEL_FRONTIER.csv"
    df_front.to_csv(out_csv, index=False)
    print(f"  Saved Model Frontier -> {out_csv}")

if __name__ == "__main__":
    main()
