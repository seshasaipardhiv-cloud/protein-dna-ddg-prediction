"""
Stage 81 - Script 10: MAE / RMSE Pareto Frontier Analysis
Maps the explicit tradeoff between L1 (MAE) and L2 (MSE/RMSE) objectives
by evaluating regularized models across the convex combination:
  Loss(alpha) = (1 - alpha) * L_MAE + alpha * L_MSE
on the locked development evaluation cohort (50 complexes, 295 mutations).
Outputs:
  results/stage81/STAGE81_MAE_RMSE_FRONTIER.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.optimize import minimize

def main():
    print("=== Stage 81 - Step 10: MAE / RMSE Pareto Frontier Analysis ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Development universe only
    df_dyn_dev = df_dyn[df_dyn['split'] == 'development'].reset_index(drop=True)
    df_thermo_dev = df_thermo[df_thermo['split'] == 'development'].reset_index(drop=True)
    df_arch_dev = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_ssl_dev = df_ssl[df_ssl['split'] == 'development'].reset_index(drop=True)
    
    df = pd.merge(df_dyn_dev, df_thermo_dev[['entry_idx', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on='entry_idx')
    df = pd.merge(df, df_arch_dev[['entry_idx', 'archetype_id']], on='entry_idx')
    df = pd.merge(df, df_ssl_dev[['entry_idx', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on='entry_idx')
    df = pd.merge(df, df_latent[['mutation_key', 'target_model_d_hierarchical']], on='mutation_key')
    
    train_mask = (df['is_locked_dev'] == 0)
    locked_mask = (df['is_locked_dev'] == 1)
    
    df_tr = df[train_mask].copy().reset_index(drop=True)
    df_dev = df[locked_mask].copy().reset_index(drop=True)
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_mean_disp',
        'ensemble_var_disp',
        'state_heterogeneity',
        'clash_relief',
        'contact_occupancy_wt',
        'delta_contact_occupancy',
        'delta_e_vdw',
        'delta_e_coul',
        'delta_e_solvation',
        'delta_e_dna_deformation',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion',
        'thermodynamic_free_energy_proxy_F',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1',
        'ssl_latent_2',
        'ssl_latent_3'
    ]
    
    X_tr = df_tr[feature_cols].fillna(0.0).values
    y_tr = df_tr['target_model_d_hierarchical'].values
    
    X_dev = df_dev[feature_cols].fillna(0.0).values
    y_dev = df_dev['target_model_d_hierarchical'].values
    sst_dev = float(np.sum((y_dev - np.mean(y_dev)) ** 2))
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_dev_sc = scaler.transform(X_dev)
    
    # 2. Fit MAE-specialist model (Huber epsilon=1.0) and MSE-specialist model (Ridge alpha=20)
    model_mae = HuberRegressor(epsilon=1.0, alpha=50.0, max_iter=300)
    model_mae.fit(X_tr_sc, y_tr)
    pred_mae_dev = model_mae.predict(X_dev_sc)
    
    model_mse = Ridge(alpha=50.0, random_state=42)
    model_mse.fit(X_tr_sc, y_tr)
    pred_mse_dev = model_mse.predict(X_dev_sc)
    
    # Evaluate frontier by varying alpha from 0.0 (pure MAE) to 1.0 (pure MSE)
    alphas = np.linspace(0.0, 1.0, 11)
    frontier_records = []
    
    print("\n  " + "="*80)
    print("  MAE / RMSE PARETO FRONTIER (LOCKED DEV COHORT, N=295)")
    print("  " + "="*80)
    print(f"  {'Alpha (MSE Weight)':20s} | {'MAE':8s} | {'RMSE':8s} | {'SSE':8s} | {'Dev R2':8s}")
    print("  " + "-"*80)
    
    for a in alphas:
        p_blend = (1.0 - a) * pred_mae_dev + a * pred_mse_dev
        
        mae = float(mean_absolute_error(y_dev, p_blend))
        rmse = float(np.sqrt(mean_squared_error(y_dev, p_blend)))
        sse = float(np.sum((y_dev - p_blend) ** 2))
        r2 = float(1.0 - sse / sst_dev)
        
        print(f"  {a:20.2f} | {mae:8.4f} | {rmse:8.4f} | {sse:8.2f} | {r2:8.4f}")
        
        frontier_records.append({
            "alpha_mse_weight": float(a),
            "dev_mae": mae,
            "dev_rmse": rmse,
            "dev_sse": sse,
            "dev_r2": r2
        })
        
    df_frontier = pd.DataFrame(frontier_records)
    
    # Determine Pareto optimality: non-dominated if no other point has both lower MAE and lower RMSE
    pareto_bool = []
    for i, r in df_frontier.iterrows():
        dominated = False
        for j, o in df_frontier.iterrows():
            if (o['dev_mae'] <= r['dev_mae']) and (o['dev_rmse'] <= r['dev_rmse']) and ((o['dev_mae'] < r['dev_mae']) or (o['dev_rmse'] < r['dev_rmse'])):
                dominated = True
                break
        pareto_bool.append(not dominated)
        
    df_frontier['is_pareto_optimal'] = pareto_bool
    print("  " + "="*80 + "\n")
    
    out_csv = "results/stage81/STAGE81_MAE_RMSE_FRONTIER.csv"
    df_frontier.to_csv(out_csv, index=False)
    print(f"  Saved MAE/RMSE Pareto Frontier -> {out_csv}")

if __name__ == "__main__":
    main()
