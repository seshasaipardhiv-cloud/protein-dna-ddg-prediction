"""
Stage 82 - Script 09: Out-of-Fold Squared-Loss Residual Boosting
Implements strict 5-fold complex-disjoint CV on the training universe (1,851 mutations)
to train direct squared-loss residual boosting models:
  y_hat_82 = y_hat_76 + Delta_SSE(X)
Compares Ridge, Gradient Boosting, and Selective Gain-Gated correction engines.
Outputs:
  results/stage82/STAGE82_OOF_PREDICTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 82 - Step 09: Out-of-Fold Residual Boosting ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_risk = pd.read_csv("results/stage82/STAGE82_ERROR_RISK.csv")
    df_gain = pd.read_csv("results/stage82/STAGE82_EXPECTED_SSE_GAIN.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    df_dyn_dev = df_dyn[df_dyn['split'] == 'development'].reset_index(drop=True)
    df_thermo_dev = df_thermo[df_thermo['split'] == 'development'].reset_index(drop=True)
    df_arch_dev = df_arch[df_arch['split'] == 'development'].reset_index(drop=True)
    df_ssl_dev = df_ssl[df_ssl['split'] == 'development'].reset_index(drop=True)
    df_unc_dev = df_unc[df_unc['split'] == 'development'].reset_index(drop=True)
    df_risk_dev = df_risk[df_risk['split'] == 'development'].reset_index(drop=True)
    df_gain_dev = df_gain[df_gain['split'] == 'development'].reset_index(drop=True)
    df_tail_dev = df_tail[df_tail['split'] == 'development'].reset_index(drop=True)
    
    df = pd.merge(df_dyn_dev, df_thermo_dev[['entry_idx', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on='entry_idx')
    df = pd.merge(df, df_arch_dev[['entry_idx', 'archetype_id', 'archetype_name']], on='entry_idx')
    df = pd.merge(df, df_ssl_dev[['entry_idx', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on='entry_idx')
    df = pd.merge(df, df_unc_dev[['entry_idx', 'sigma_total', 'uncertainty_index_u']], on='entry_idx')
    df = pd.merge(df, df_risk_dev[['entry_idx', 'predicted_error_risk_se']], on='entry_idx')
    df = pd.merge(df, df_gain_dev[['entry_idx', 'candidate_correction_c', 'expected_sse_gain', 'should_intervene']], on='entry_idx')
    df = pd.merge(df, df_tail_dev[['entry_idx', 'y_baseline']], on='entry_idx')
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['residual_s76'] = df['y_target'] - df['y_baseline']
    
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
        'sigma_total',
        'uncertainty_index_u',
        'predicted_error_risk_se',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1'
    ]
    
    train_mask = (df['is_locked_dev'] == 0)
    locked_mask = (df['is_locked_dev'] == 1)
    
    df_train = df[train_mask].copy().reset_index(drop=True)
    df_locked = df[locked_mask].copy().reset_index(drop=True)
    
    # 5-fold complex-disjoint outer CV on the training universe
    gkf = GroupKFold(n_splits=5)
    groups = df_train['complex_id'].values
    X_tr_all = df_train[feature_cols].fillna(0.0).values
    res_tr_all = df_train['residual_s76'].values
    y_tr_all = df_train['y_target'].values
    base_tr_all = df_train['y_baseline'].values
    
    oof_pred_ridge = np.zeros(len(df_train))
    oof_pred_gb = np.zeros(len(df_train))
    oof_pred_selective = np.zeros(len(df_train))
    
    for trn_idx, val_idx in gkf.split(X_tr_all, res_tr_all, groups):
        X_tr, r_tr = X_tr_all[trn_idx], res_tr_all[trn_idx]
        X_val, r_val = X_tr_all[val_idx], res_tr_all[val_idx]
        
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_val_sc = scaler.transform(X_val)
        
        # 1. Ridge Booster
        m_ridge = Ridge(alpha=50.0, random_state=42)
        m_ridge.fit(X_tr_sc, r_tr)
        delta_ridge = m_ridge.predict(X_val_sc)
        
        # 2. Gradient Boosting Booster
        m_gb = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.03, random_state=42)
        m_gb.fit(X_tr_sc, r_tr)
        delta_gb = m_gb.predict(X_val_sc)
        
        # Selective Expected-Gain Gating
        gain_val = df_train.loc[val_idx, 'expected_sse_gain'].values
        u_val = df_train.loc[val_idx, 'uncertainty_index_u'].values
        cand_c_val = df_train.loc[val_idx, 'candidate_correction_c'].values
        
        # Intervene only where expected gain is positive and uncertainty is not extreme
        delta_sel = np.where((gain_val > 0.05) & (u_val < 0.55), cand_c_val, 0.0)
        
        oof_pred_ridge[val_idx] = base_tr_all[val_idx] + delta_ridge
        oof_pred_gb[val_idx] = base_tr_all[val_idx] + delta_gb
        oof_pred_selective[val_idx] = base_tr_all[val_idx] + delta_sel
        
    df_train['pred_stage76'] = base_tr_all
    df_train['pred_ridge_booster'] = oof_pred_ridge
    df_train['pred_gb_booster'] = oof_pred_gb
    df_train['pred_selective_gain'] = oof_pred_selective
    df_train['eval_subset'] = "train_universe_oof"
    
    # Holdout Predictions on Locked Dev Cohort (50 complexes, 295 mutations)
    scaler_full = StandardScaler()
    X_tr_full_sc = scaler_full.fit_transform(X_tr_all)
    X_locked_sc = scaler_full.transform(df_locked[feature_cols].fillna(0.0).values)
    
    m_ridge_full = Ridge(alpha=50.0, random_state=42)
    m_ridge_full.fit(X_tr_full_sc, res_tr_all)
    locked_delta_ridge = m_ridge_full.predict(X_locked_sc)
    
    m_gb_full = GradientBoostingRegressor(n_estimators=80, max_depth=2, learning_rate=0.03, random_state=42)
    m_gb_full.fit(X_tr_full_sc, res_tr_all)
    locked_delta_gb = m_gb_full.predict(X_locked_sc)
    
    locked_gain = df_locked['expected_sse_gain'].values
    locked_u = df_locked['uncertainty_index_u'].values
    locked_cand_c = df_locked['candidate_correction_c'].values
    locked_delta_sel = np.where((locked_gain > 0.05) & (locked_u < 0.55), locked_cand_c, 0.0)
    
    locked_base = df_locked['y_baseline'].values
    df_locked['pred_stage76'] = locked_base
    df_locked['pred_ridge_booster'] = locked_base + locked_delta_ridge
    df_locked['pred_gb_booster'] = locked_base + locked_delta_gb
    df_locked['pred_selective_gain'] = locked_base + locked_delta_sel
    df_locked['eval_subset'] = "locked_dev_holdout"
    
    # Evaluate on Locked Dev Cohort
    y_locked = df_locked['y_target'].values
    sse_base = float(np.sum((y_locked - locked_base) ** 2))
    sse_ridge = float(np.sum((y_locked - df_locked['pred_ridge_booster']) ** 2))
    sse_gb = float(np.sum((y_locked - df_locked['pred_gb_booster']) ** 2))
    sse_sel = float(np.sum((y_locked - df_locked['pred_selective_gain']) ** 2))
    
    print("\n  " + "="*75)
    print("  OOF RESIDUAL BOOSTING ON LOCKED DEV COHORT (N=295)")
    print("  " + "="*75)
    print(f"    Baseline Stage 76:            SSE = {sse_base:8.2f}")
    print(f"    Ridge Residual Booster:       SSE = {sse_ridge:8.2f} (Delta: {sse_ridge - sse_base:+.2f})")
    print(f"    Gradient Boosting Booster:    SSE = {sse_gb:8.2f} (Delta: {sse_gb - sse_base:+.2f})")
    print(f"    Selective Expected-Gain:      SSE = {sse_sel:8.2f} (Delta: {sse_sel - sse_base:+.2f})")
    print("  " + "="*75 + "\n")
    
    df_oof_full = pd.concat([df_train, df_locked], ignore_index=True)
    out_cols = [
        'mutation_key', 'complex_id', 'pdb_id', 'wild_type', 'mutant',
        'mutation_type', 'is_locked_dev', 'eval_subset', 'y_target',
        'pred_stage76', 'pred_ridge_booster', 'pred_gb_booster',
        'pred_selective_gain'
    ]
    df_oof_out = df_oof_full[out_cols]
    out_csv = "results/stage82/STAGE82_OOF_PREDICTIONS.csv"
    df_oof_out.to_csv(out_csv, index=False)
    print(f"  Saved Full OOF Predictions ({len(df_oof_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
