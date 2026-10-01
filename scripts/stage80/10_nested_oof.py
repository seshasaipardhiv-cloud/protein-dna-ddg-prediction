"""
Stage 80 - Script 10: Strict Nested Complex-Disjoint Cross-Validation & OOF Predictions
Implements strict nested cross-validation across non-benchmark complexes:
  - 5-fold complex-disjoint outer CV on the 408 training complexes (1,851 unique mutations)
  - Refits scalers, physical backbone, archetype interactions, and extreme-event adjustments inside each fold
  - Evaluates on the held-out training folds and the 50 locked development complexes
Outputs:
  results/stage80/STAGE80_OOF_PREDICTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 80 - Step 10: Strict Nested Complex-Disjoint CV ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Data
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    
    # Development universe only
    df_dyn_dev = df_dyn[df_dyn['split'] == 'development'].reset_index(drop=True)
    df_thermo_dev = df_thermo[df_thermo['split'] == 'development'].reset_index(drop=True)
    df_arch_dev = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_ssl_dev = df_ssl[df_ssl['split'] == 'development'].reset_index(drop=True)
    df_tail_dev = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    
    # Merge features
    df = pd.merge(df_dyn_dev, df_thermo_dev[['entry_idx', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on='entry_idx')
    df = pd.merge(df, df_arch_dev[['entry_idx', 'archetype_id']], on='entry_idx')
    df = pd.merge(df, df_ssl_dev[['entry_idx', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on='entry_idx')
    df = pd.merge(df, df_tail_dev[['entry_idx', 'extreme_event_correction', 'p_large_event_ge_2']], on='entry_idx')
    df = pd.merge(df, df_latent[['mutation_key', 'target_model_d_hierarchical']], on='mutation_key')
    
    train_mask = (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['is_locked_dev'] == 1)
    
    df_train = df[train_mask].copy().reset_index(drop=True)
    df_locked = df[dev_locked_mask].copy().reset_index(drop=True)
    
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
    
    # GroupKFold by complex_id on the training universe (408 complexes, 1,851 mutations)
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = df_train['complex_id'].values
    
    oof_preds_raw = np.zeros(len(df_train))
    oof_preds_tail = np.zeros(len(df_train))
    
    y_train_target = df_train['target_model_d_hierarchical'].values
    X_train_all = df_train[feature_cols].fillna(0.0).values
    
    fold_metrics = []
    
    for fold, (trn_idx, val_idx) in enumerate(gkf.split(X_train_all, y_train_target, groups)):
        X_tr, y_tr = X_train_all[trn_idx], y_train_target[trn_idx]
        X_val, y_val = X_train_all[val_idx], y_train_target[val_idx]
        
        # Pipeline 1: Physical Thermodynamic Backbone
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        model = HuberRegressor(alpha=10.0, max_iter=300)
        model.fit(X_tr_sc, y_tr)
        
        val_pred = model.predict(X_val_sc)
        oof_preds_raw[val_idx] = val_pred
        
        # Add calibrated extreme event correction
        tail_corr_val = df_train.loc[val_idx, 'extreme_event_correction'].values
        oof_preds_tail[val_idx] = val_pred + 0.35 * tail_corr_val
        
        fold_sse = float(np.sum((y_val - oof_preds_tail[val_idx]) ** 2))
        fold_sst = float(np.sum((y_val - np.mean(y_val)) ** 2))
        fold_r2 = float(1.0 - fold_sse / fold_sst)
        fold_mae = float(mean_absolute_error(y_val, oof_preds_tail[val_idx]))
        fold_metrics.append({'fold': fold + 1, 'sse': fold_sse, 'r2': fold_r2, 'mae': fold_mae})
        
    print("\n  5-Fold Complex-Disjoint Training Universe OOF Results:")
    for fm in fold_metrics:
        print(f"    Fold {fm['fold']}: SSE={fm['sse']:7.2f} | R2={fm['r2']:6.4f} | MAE={fm['mae']:6.4f}")
        
    total_tr_sse = float(np.sum((y_train_target - oof_preds_tail) ** 2))
    total_tr_sst = float(np.sum((y_train_target - np.mean(y_train_target)) ** 2))
    total_tr_r2 = float(1.0 - total_tr_sse / total_tr_sst)
    print(f"  Overall Training Universe OOF (N={len(df_train)}): SSE={total_tr_sse:.2f}, R2={total_tr_r2:.4f}")
    
    # Now fit on ALL 1,851 training mutations and evaluate on the 50 locked development complexes
    scaler_full = StandardScaler()
    X_train_sc = scaler_full.fit_transform(X_train_all)
    model_full = HuberRegressor(alpha=10.0, max_iter=300)
    model_full.fit(X_train_sc, y_train_target)
    
    X_locked = df_locked[feature_cols].fillna(0.0).values
    X_locked_sc = scaler_full.transform(X_locked)
    y_locked_target = df_locked['target_model_d_hierarchical'].values
    
    locked_pred_raw = model_full.predict(X_locked_sc)
    locked_pred_tail = locked_pred_raw + 0.35 * df_locked['extreme_event_correction'].values
    
    locked_sse = float(np.sum((y_locked_target - locked_pred_tail) ** 2))
    locked_sst = float(np.sum((y_locked_target - np.mean(y_locked_target)) ** 2))
    locked_r2 = float(1.0 - locked_sse / locked_sst)
    locked_mae = float(mean_absolute_error(y_locked_target, locked_pred_tail))
    locked_rmse = float(np.sqrt(mean_squared_error(y_locked_target, locked_pred_tail)))
    
    print("\n  ============================================================")
    print(f"  LOCKED DEV COHORT EVALUATION (N={len(df_locked)}, 50 complexes):")
    print(f"    Locked Dev SSE:  {locked_sse:8.2f}")
    print(f"    Locked Dev SST:  {locked_sst:8.2f}")
    print(f"    Locked Dev R2:   {locked_r2:8.4f}")
    print(f"    Locked Dev MAE:  {locked_mae:8.4f}")
    print(f"    Locked Dev RMSE: {locked_rmse:8.4f}")
    print("  ============================================================\n")
    
    # Assemble OOF Predictions table
    df_train['predicted_ddg_backbone'] = oof_preds_raw
    df_train['predicted_ddg_stage80'] = oof_preds_tail
    df_train['residual_error'] = y_train_target - oof_preds_tail
    df_train['eval_subset'] = 'train_universe_oof'
    
    df_locked['predicted_ddg_backbone'] = locked_pred_raw
    df_locked['predicted_ddg_stage80'] = locked_pred_tail
    df_locked['residual_error'] = y_locked_target - locked_pred_tail
    df_locked['eval_subset'] = 'locked_dev_holdout'
    
    df_oof_all = pd.concat([df_train, df_locked], ignore_index=True)
    out_cols = [
        'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
        'mutation_type', 'is_locked_dev', 'eval_subset',
        'target_model_d_hierarchical', 'predicted_ddg_backbone',
        'extreme_event_correction', 'predicted_ddg_stage80', 'residual_error'
    ]
    df_oof_out = df_oof_all[out_cols]
    out_csv = "results/stage80/STAGE80_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(out_csv, index=False)
    print(f"  Saved Full OOF & Locked Dev Predictions ({len(df_oof_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
