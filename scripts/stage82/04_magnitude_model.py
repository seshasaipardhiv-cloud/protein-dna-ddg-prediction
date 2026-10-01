"""
Stage 82 - Script 04: Error Magnitude Model (E[|e| | X])
Predicts the expected magnitude of prediction error m(X) = E[|e| | X].
Combines with the calibrated sign model to formulate robust unsigned-then-signed predictions:
  e_hat = sign(p_hat) * m_hat
Outputs:
  results/stage82/STAGE82_MAGNITUDE_MODEL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 82 - Step 04: Error Magnitude Modeling ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tail[['entry_idx', 'split', 'y_baseline']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['e_baseline'] = df['y_target'] - df['y_baseline']
    df['abs_e_baseline'] = np.abs(df['e_baseline'])
    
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
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    y_tr_mag = df.loc[train_mask, 'abs_e_baseline'].fillna(0.5).values
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # Train robust magnitude regressor (Huber epsilon=1.35)
    reg_mag = HuberRegressor(epsilon=1.35, alpha=20.0, max_iter=300)
    reg_mag.fit(X_tr_sc, y_tr_mag)
    
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    pred_mag = np.maximum(0.15, reg_mag.predict(X_all_sc))
    
    df['predicted_error_magnitude_m'] = pred_mag
    
    # Diagnostic on Locked Dev
    y_locked_mag = df.loc[dev_locked_mask, 'abs_e_baseline'].values
    p_locked_mag = pred_mag[dev_locked_mask]
    
    mae_mag = float(mean_absolute_error(y_locked_mag, p_locked_mag))
    rmse_mag = float(np.sqrt(mean_squared_error(y_locked_mag, p_locked_mag)))
    
    print("\n  " + "="*70)
    print("  ERROR MAGNITUDE ESTIMATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Magnitude Prediction MAE:  {mae_mag:.4f} kcal/mol")
    print(f"    Magnitude Prediction RMSE: {rmse_mag:.4f} kcal/mol")
    print(f"    Mean Predicted Magnitude:  {p_locked_mag.mean():.4f} kcal/mol")
    print(f"    Mean Realized Magnitude:   {y_locked_mag.mean():.4f} kcal/mol")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'predicted_error_magnitude_m'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage82/STAGE82_MAGNITUDE_MODEL.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Magnitude Predictions ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
