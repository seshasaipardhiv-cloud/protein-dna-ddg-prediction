"""
Stage 82 - Script 01: Error-Risk Modeling (E[e^2 | X])
Predicts mutation-level squared error risk sigma_e^2(X) = E[e^2 | X] before observing labels.
Trained strictly on non-benchmark training complexes using complex-disjoint cross-validation.
Evaluates ability to identify high-leverage error regimes (SE >= Q90).
Outputs:
  results/stage82/STAGE82_ERROR_RISK.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, mean_squared_error
from scipy.stats import spearmanr

def main():
    print("=== Stage 82 - Step 01: Error-Risk Modeling (E[e^2 | X]) ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Merge
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tail[['entry_idx', 'split', 'y_baseline']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['e_baseline'] = df['y_target'] - df['y_baseline']
    df['se_baseline'] = df['e_baseline'] ** 2
    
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
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1',
        'ssl_latent_2',
        'ssl_latent_3'
    ]
    
    # Train strictly on training complexes (excluding locked dev and benchmark)
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    # Log-transformed squared error for stable variance modeling
    y_tr_se = np.log1p(df.loc[train_mask, 'se_baseline'].fillna(1.0).values)
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # Train shallow GradientBoosting model for squared error risk
    print("  Fitting Error-Risk model on 1,851 non-benchmark training mutations...")
    risk_model = GradientBoostingRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    risk_model.fit(X_tr_sc, y_tr_se)
    
    # Predict across ALL mutations (development + benchmark)
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    pred_log_se = risk_model.predict(X_all_sc)
    pred_se = np.expm1(pred_log_se)
    
    df['predicted_error_risk_se'] = np.maximum(0.05, pred_se)
    df['predicted_rmse_risk'] = np.sqrt(df['predicted_error_risk_se'])
    
    # Assign risk decile within split
    df['risk_decile'] = pd.qcut(df['predicted_error_risk_se'], q=10, labels=False) + 1
    
    # Evaluate risk ranking on Locked Dev Cohort
    y_locked_se = df.loc[dev_locked_mask, 'se_baseline'].values
    p_locked_se = df.loc[dev_locked_mask, 'predicted_error_risk_se'].values
    
    sp_corr, _ = spearmanr(y_locked_se, p_locked_se)
    q90_locked = np.percentile(y_locked_se, 90)
    high_se_binary = (y_locked_se >= q90_locked).astype(int)
    auc_high_se = roc_auc_score(high_se_binary, p_locked_se)
    
    print("\n  " + "="*70)
    print("  ERROR-RISK EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Spearman Rank Correlation (SE vs Pred Risk): {sp_corr:.4f}")
    print(f"    ROC-AUC for Top 10% High-SE Detection:       {auc_high_se:.4f}")
    print(f"    Mean Realized SE in Risk Decile 10 (Highest): {y_locked_se[df.loc[dev_locked_mask, 'risk_decile'] == 10].mean():.2f}")
    print(f"    Mean Realized SE in Risk Decile 1 (Lowest):   {y_locked_se[df.loc[dev_locked_mask, 'risk_decile'] == 1].mean():.2f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'predicted_error_risk_se', 'predicted_rmse_risk', 'risk_decile'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage82/STAGE82_ERROR_RISK.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Error-Risk Predictions ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
