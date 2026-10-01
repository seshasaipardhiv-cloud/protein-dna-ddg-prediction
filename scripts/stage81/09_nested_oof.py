"""
Stage 81 - Script 09: Strict Nested Complex-Disjoint OOF & Complex Error Decomposition
Executes strict 5-fold complex-disjoint cross-validation on the 408 training complexes (1,851 mutations),
and evaluates on the locked development evaluation cohort (50 complexes, 295 mutations).
Computes complex-level error decomposition to identify complexes dominating total SSE and systematic bias.
Outputs:
  results/stage81/STAGE81_OOF_PREDICTIONS.csv
  results/stage81/STAGE81_COMPLEX_ERROR_ANALYSIS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 81 - Step 09: Strict Nested Complex-Disjoint OOF & Complex Analysis ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_tail = pd.read_csv("results/stage81/STAGE81_TAIL_SHRINKAGE.csv")
    df_routed = pd.read_csv("results/stage81/STAGE81_ROUTED_PREDICTIONS.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Development universe only
    df_dyn_dev = df_dyn[df_dyn['split'] == 'development'].reset_index(drop=True)
    df_thermo_dev = df_thermo[df_thermo['split'] == 'development'].reset_index(drop=True)
    df_arch_dev = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_ssl_dev = df_ssl[df_ssl['split'] == 'development'].reset_index(drop=True)
    df_unc_dev = df_unc[df_unc['split'] == 'development'].reset_index(drop=True)
    df_tail_dev = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    df_routed_dev = df_routed[df_routed['split'] == 'development'].reset_index(drop=True)
    
    df = pd.merge(df_dyn_dev, df_thermo_dev[['entry_idx', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on='entry_idx')
    df = pd.merge(df, df_arch_dev[['entry_idx', 'archetype_id', 'archetype_name']], on='entry_idx')
    df = pd.merge(df, df_ssl_dev[['entry_idx', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on='entry_idx')
    df = pd.merge(df, df_unc_dev[['entry_idx', 'sigma_total', 'uncertainty_index_u']], on='entry_idx')
    df = pd.merge(df, df_tail_dev[['entry_idx', 'shrunk_tail_correction']], on='entry_idx')
    df = pd.merge(df, df_routed_dev[['entry_idx', 'pred_routed_stage81', 'assigned_expert']], on='entry_idx')
    df = pd.merge(df, df_latent[['mutation_key', 'target_model_d_hierarchical']], on='mutation_key')
    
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
    
    train_mask = (df['is_locked_dev'] == 0)
    locked_mask = (df['is_locked_dev'] == 1)
    
    df_train = df[train_mask].copy().reset_index(drop=True)
    df_locked = df[locked_mask].copy().reset_index(drop=True)
    
    # 5-fold complex-disjoint outer CV on the training universe (1,851 mutations across 408 complexes)
    gkf = GroupKFold(n_splits=5)
    groups = df_train['complex_id'].values
    X_train_all = df_train[feature_cols].fillna(0.0).values
    y_train_all = df_train['target_model_d_hierarchical'].values
    
    oof_preds_stage81 = np.zeros(len(df_train))
    
    for trn_idx, val_idx in gkf.split(X_train_all, y_train_all, groups):
        X_tr, y_tr = X_train_all[trn_idx], y_train_all[trn_idx]
        X_val, y_val = X_train_all[val_idx], y_train_all[val_idx]
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        # Fit Huber core model (epsilon=1.0, alpha=50)
        core_m = HuberRegressor(epsilon=1.0, alpha=50.0, max_iter=300)
        core_m.fit(X_tr_sc, y_tr)
        
        val_core_pred = core_m.predict(X_val_sc)
        val_shrunk_tail = df_train.loc[val_idx, 'shrunk_tail_correction'].values
        val_u = df_train.loc[val_idx, 'uncertainty_index_u'].values
        
        # Conservative routing inside fold
        val_routed = np.where(val_u < 0.55, val_core_pred + val_shrunk_tail, val_core_pred)
        oof_preds_stage81[val_idx] = val_routed
        
    df_train['predicted_ddg_stage81'] = oof_preds_stage81
    df_train['residual_stage81'] = y_train_all - oof_preds_stage81
    df_train['eval_subset'] = "train_universe_oof"
    
    # Locked Dev Predictions
    scaler_full = StandardScaler()
    X_train_sc = scaler_full.fit_transform(X_train_all)
    X_locked_sc = scaler_full.transform(df_locked[feature_cols].fillna(0.0).values)
    
    core_full = HuberRegressor(epsilon=1.0, alpha=50.0, max_iter=300)
    core_full.fit(X_train_sc, y_train_all)
    
    locked_core_pred = core_full.predict(X_locked_sc)
    locked_shrunk_tail = df_locked['shrunk_tail_correction'].values
    locked_u = df_locked['uncertainty_index_u'].values
    locked_routed = np.where(locked_u < 0.55, locked_core_pred + locked_shrunk_tail, locked_core_pred)
    
    y_locked_all = df_locked['target_model_d_hierarchical'].values
    df_locked['predicted_ddg_stage81'] = locked_routed
    df_locked['residual_stage81'] = y_locked_all - locked_routed
    df_locked['eval_subset'] = "locked_dev_holdout"
    
    # Overall metrics on locked dev cohort
    locked_sse = float(np.sum((y_locked_all - locked_routed) ** 2))
    locked_sst = float(np.sum((y_locked_all - np.mean(y_locked_all)) ** 2))
    locked_r2 = float(1.0 - locked_sse / locked_sst)
    locked_mae = float(mean_absolute_error(y_locked_all, locked_routed))
    locked_rmse = float(np.sqrt(mean_squared_error(y_locked_all, locked_routed)))
    
    print("\n  ============================================================")
    print(f"  STAGE 81 LOCKED DEV COHORT EVALUATION (N={len(df_locked)}, 50 complexes):")
    print(f"    Locked Dev SSE:  {locked_sse:8.2f}")
    print(f"    Locked Dev SST:  {locked_sst:8.2f}")
    print(f"    Locked Dev R2:   {locked_r2:8.4f}")
    print(f"    Locked Dev MAE:  {locked_mae:8.4f}")
    print(f"    Locked Dev RMSE: {locked_rmse:8.4f}")
    print("  ============================================================\n")
    
    # Save OOF Predictions
    df_oof_full = pd.concat([df_train, df_locked], ignore_index=True)
    out_cols_oof = [
        'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
        'mutation_type', 'is_locked_dev', 'eval_subset',
        'target_model_d_hierarchical', 'predicted_ddg_stage81',
        'residual_stage81', 'uncertainty_index_u', 'assigned_expert'
    ]
    df_oof_out = df_oof_full[out_cols_oof]
    out_oof_csv = "results/stage81/STAGE81_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(out_oof_csv, index=False)
    print(f"  Saved OOF Predictions ({len(df_oof_out)} rows) -> {out_oof_csv}")
    
    # 2. Complex-Level Error Decomposition (Part 21)
    cmpx_rows = []
    for cmpx, grp in df_oof_full.groupby('complex_id'):
        n_c = len(grp)
        y_c = grp['target_model_d_hierarchical'].values
        p_c = grp['predicted_ddg_stage81'].values
        res_c = grp['residual_stage81'].values
        
        sse_c = float(np.sum(res_c ** 2))
        mae_c = float(mean_absolute_error(y_c, p_c))
        rmse_c = float(np.sqrt(mean_squared_error(y_c, p_c)))
        mean_bias_c = float(np.mean(res_c))
        
        if mean_bias_c > 0.30:
            bias_dir = "Systematic_Underprediction"
        elif mean_bias_c < -0.30:
            bias_dir = "Systematic_Overprediction"
        else:
            bias_dir = "Balanced"
            
        r0 = grp.iloc[0]
        cmpx_rows.append({
            "complex_id": cmpx,
            "pdb_id": r0['pdb_id'],
            "is_locked_dev": int(r0['is_locked_dev']),
            "mutation_count": n_c,
            "complex_sse": sse_c,
            "complex_mae": mae_c,
            "complex_rmse": rmse_c,
            "mean_residual_bias": mean_bias_c,
            "bias_direction": bias_dir,
            "dominant_archetype": str(r0.get('archetype_name', 'Unknown')),
            "mean_uncertainty_u": float(grp['uncertainty_index_u'].mean())
        })
        
    df_cmpx = pd.DataFrame(cmpx_rows)
    df_cmpx = df_cmpx.sort_values(by='complex_sse', ascending=False).reset_index(drop=True)
    out_cmpx_csv = "results/stage81/STAGE81_COMPLEX_ERROR_ANALYSIS.csv"
    df_cmpx.to_csv(out_cmpx_csv, index=False)
    print(f"  Saved Complex Error Analysis ({len(df_cmpx)} complexes) -> {out_cmpx_csv}")
    
    print("\n  Top 5 Complexes Dominating SSE (Development Universe):")
    for _, r in df_cmpx.head(5).iterrows():
        print(f"    {r['complex_id']:25s} | N={r['mutation_count']:3d} | SSE={r['complex_sse']:8.2f} | MAE={r['complex_mae']:6.4f} | Bias={r['bias_direction']}")

if __name__ == "__main__":
    main()
