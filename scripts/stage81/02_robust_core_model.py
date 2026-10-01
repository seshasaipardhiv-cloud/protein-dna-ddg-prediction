"""
Stage 81 - Script 02: Robust Core Model & MAE/Huber/MSE Loss Optimization
Compares Ridge (MSE), Quantile (MAE), and Huber regressors across delta thresholds
to identify the optimal loss function for the central bulk (|e| < 2.0).
Evaluates exclusively on the locked development evaluation cohort (50 complexes, 295 mutations).
Outputs:
  results/stage81/STAGE81_ROBUST_CORE_EVAL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor, QuantileRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 81 - Step 02: Robust Core Model & Loss Optimization ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    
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
    dev_mask = (df['is_locked_dev'] == 1)
    
    df_tr = df[train_mask].copy().reset_index(drop=True)
    df_dev = df[dev_mask].copy().reset_index(drop=True)
    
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
    
    candidates = [
        ("Ridge (MSE Loss, alpha=20)", Ridge(alpha=20.0, random_state=42), "MSE"),
        ("Ridge (MSE Loss, alpha=50)", Ridge(alpha=50.0, random_state=42), "MSE"),
        ("Huber Regressor (delta=1.35, alpha=10)", HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=300), "Huber"),
        ("Huber Regressor (delta=1.10, alpha=10)", HuberRegressor(epsilon=1.10, alpha=10.0, max_iter=300), "Huber"),
        ("Huber Regressor (delta=1.00, alpha=20)", HuberRegressor(epsilon=1.00, alpha=20.0, max_iter=300), "Huber"),
        ("Huber Regressor (delta=1.00, alpha=50)", HuberRegressor(epsilon=1.00, alpha=50.0, max_iter=300), "Huber"),
        ("Gradient Boosting (Huber Loss, max_depth=3)", GradientBoostingRegressor(loss='huber', n_estimators=100, max_depth=3, random_state=42), "GB_Huber")
    ]
    
    results = []
    print("\n  " + "="*85)
    print("  ROBUST CORE MODEL ABLATION ON LOCKED DEV COHORT (N=295 MUTATIONS, 50 COMPLEXES)")
    print("  " + "="*85)
    print(f"  {'Model Name':42s} | {'Loss':9s} | {'SSE':8s} | {'MAE':6s} | {'RMSE':6s} | {'Dev R2':7s}")
    print("  " + "-"*85)
    
    for name, model, loss_t in candidates:
        model.fit(X_tr_sc, y_tr)
        pred = model.predict(X_dev_sc)
        
        sse = float(np.sum((y_dev - pred) ** 2))
        mae = float(mean_absolute_error(y_dev, pred))
        rmse = float(np.sqrt(mean_squared_error(y_dev, pred)))
        r2 = float(1.0 - sse / sst_dev)
        
        # Central MAE (|e| < 2.0)
        central_mask = np.abs(y_dev - pred) < 2.0
        c_mae = float(mean_absolute_error(y_dev[central_mask], pred[central_mask]))
        
        print(f"  {name:42s} | {loss_t:9s} | {sse:8.2f} | {mae:6.4f} | {rmse:6.4f} | {r2:7.4f}")
        
        results.append({
            "model_name": name,
            "loss_type": loss_t,
            "fixed_dev_sse": sse,
            "fixed_dev_mae": mae,
            "fixed_dev_rmse": rmse,
            "fixed_dev_r2": r2,
            "central_mae": c_mae
        })
        
    print("  " + "="*85 + "\n")
    
    df_res = pd.DataFrame(results)
    out_csv = "results/stage81/STAGE81_ROBUST_CORE_EVAL.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved Robust Core Evaluation -> {out_csv}")

if __name__ == "__main__":
    main()
