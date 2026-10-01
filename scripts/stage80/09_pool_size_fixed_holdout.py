"""
Stage 80 - Script 09: Fixed-Complex Holdout Pool-Size Experiment
Ablates training dataset scale (Pool 1: ~1,180, Pool 2: ~1,500, Pool 3: ~1,851 Full Training Pool)
where ALL models are evaluated on the EXACT SAME locked development cohort (50 complexes, 295 mutations).
Outputs:
  results/stage80/STAGE80_POOL_SIZE_COMPARISON.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 80 - Step 09: Fixed-Complex Holdout Pool-Size Experiment ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Datasets
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    
    # Filter to Development universe (2,146 unique mutations)
    dev_filter = df_dyn['split'] == 'development'
    
    df_dyn_dev = df_dyn[dev_filter].reset_index(drop=True)
    df_thermo_dev = df_thermo[df_thermo['split'] == 'development'].reset_index(drop=True)
    df_arch_dev = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_ssl_dev = df_ssl[df_ssl['split'] == 'development'].reset_index(drop=True)
    
    # Merge features
    df = pd.merge(df_dyn_dev, df_thermo_dev[['entry_idx', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on='entry_idx')
    df = pd.merge(df, df_arch_dev[['entry_idx', 'archetype_id']], on='entry_idx')
    df = pd.merge(df, df_ssl_dev[['entry_idx', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on='entry_idx')
    df = pd.merge(df, df_latent[['mutation_key', 'target_model_d_hierarchical']], on='mutation_key')
    
    # Split into Fixed Locked Dev Evaluation Cohort vs Full Training Universe
    eval_mask = df['is_locked_dev'] == 1
    train_universe_mask = df['is_locked_dev'] == 0
    
    df_eval = df[eval_mask].copy().reset_index(drop=True)
    df_train_universe = df[train_universe_mask].copy().reset_index(drop=True)
    
    n_eval = len(df_eval)
    n_eval_cmpx = df_eval['complex_id'].nunique()
    print(f"  Fixed Locked Development Evaluation Cohort: {n_eval} mutations across {n_eval_cmpx} complexes.")
    
    y_eval = df_eval['target_model_d_hierarchical'].values
    sst_eval = float(np.sum((y_eval - np.mean(y_eval)) ** 2))
    
    # Feature columns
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
    
    X_eval = df_eval[feature_cols].fillna(0.0).values
    
    # Construct Pools from the training universe (never touching locked dev complexes)
    # Check historical Stage 78 complexes
    s78_file = "results/stage78/stage78_development_only.parquet"
    if os.path.exists(s78_file):
        df_s78 = pd.read_parquet(s78_file)
        s78_pdbs = set(df_s78['complex_id'].astype(str).str.upper().unique())
    else:
        s78_pdbs = set()
        
    # Pool 1: ~1,000 historical mutations
    p1_indices = df_train_universe[df_train_universe['pdb_id'].isin(s78_pdbs)].index
    if len(p1_indices) > 1000:
        pool1 = df_train_universe.loc[p1_indices[:1000]].copy()
    else:
        pool1 = df_train_universe.iloc[:1000].copy()
        
    # Pool 2: ~1,350 mutations
    pool2 = df_train_universe.iloc[:1350].copy()
    
    # Pool 3: ~1,600 mutations
    pool3 = df_train_universe.iloc[:1600].copy()
    
    # Pool 4: Full 1,851 Training Universe mutations
    pool4 = df_train_universe.copy()
    
    pools = [
        ("Pool 1: ~1,000 Historical Dev Pool", pool1),
        ("Pool 2: ~1,350 Extended Pool", pool2),
        ("Pool 3: ~1,600 High-Coverage Pool", pool3),
        ("Pool 4: Full 1,851 Non-Benchmark Training Universe", pool4)
    ]
    
    results = []
    print("\n  " + "="*80)
    print(f"  EVALUATION ON FIXED LOCKED DEV SET (N={n_eval}, SST={sst_eval:.2f})")
    print("  " + "="*80)
    print(f"  {'Pool Name':45s} | {'N_Train':7s} | {'SSE':8s} | {'MAE':6s} | {'RMSE':6s} | {'Dev R2':7s}")
    print("  " + "-"*80)
    
    for name, p_df in pools:
        X_tr = p_df[feature_cols].fillna(0.0).values
        y_tr = p_df['target_model_d_hierarchical'].values
        
        # Fit model
        pipe = Pipeline([
            ('scaler', StandardScaler()),
            ('model', Ridge(alpha=20.0, random_state=42))
        ])
        pipe.fit(X_tr, y_tr)
        
        # Evaluate on the EXACT SAME fixed locked dev cohort
        pred_eval = pipe.predict(X_eval)
        
        sse = float(np.sum((y_eval - pred_eval) ** 2))
        norm_mse = sse / n_eval
        mae = float(mean_absolute_error(y_eval, pred_eval))
        rmse = float(np.sqrt(mean_squared_error(y_eval, pred_eval)))
        r2 = float(1.0 - sse / sst_eval)
        
        # Tail SSE (|y| >= 1.5)
        tail_mask = np.abs(y_eval) >= 1.5
        tail_sse = float(np.sum((y_eval[tail_mask] - pred_eval[tail_mask]) ** 2)) if tail_mask.sum() > 0 else 0.0
        
        # Sign accuracy on significant shifts (|y| >= 0.5)
        sig_mask = np.abs(y_eval) >= 0.5
        sign_acc = float((np.sign(pred_eval[sig_mask]) == np.sign(y_eval[sig_mask])).sum() / sig_mask.sum()) if sig_mask.sum() > 0 else 0.0
        
        print(f"  {name:45s} | {len(p_df):7d} | {sse:8.2f} | {mae:6.4f} | {rmse:6.4f} | {r2:7.4f}")
        
        results.append({
            "pool_name": name,
            "n_train_mutations": len(p_df),
            "n_train_complexes": p_df['complex_id'].nunique(),
            "eval_n_mutations": n_eval,
            "eval_n_complexes": n_eval_cmpx,
            "eval_sse": sse,
            "eval_norm_mse": norm_mse,
            "eval_mae": mae,
            "eval_rmse": rmse,
            "eval_capital_r2": r2,
            "eval_tail_sse": tail_sse,
            "eval_sign_accuracy": sign_acc
        })
        
    print("  " + "="*80 + "\n")
    
    df_res = pd.DataFrame(results)
    out_csv = "results/stage80/STAGE80_POOL_SIZE_COMPARISON.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved Fixed-Holdout Pool Size Comparison -> {out_csv}")

if __name__ == "__main__":
    main()
