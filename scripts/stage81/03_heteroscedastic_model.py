"""
Stage 81 - Script 03: Heteroscedastic Uncertainty Modeling
Learns input-dependent uncertainty sigma(x) across all mutations using:
  - conformational ensemble variance Var(X)
  - measurement noise and within-mutation replicate variance
  - structural relaxation and interface disruption intensity
  - archetype novelty (distance to cluster centroid)
  - learned residual dispersion model
Produces calibrated uncertainty estimates used for adaptive shrinkage.
Outputs:
  results/stage81/STAGE81_UNCERTAINTY_MODEL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 81 - Step 03: Heteroscedastic Uncertainty Modeling ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    
    # Merge features
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    
    # Add measurement uncertainty from latent targets
    latent_var_map = dict(zip(df_latent['mutation_key'], df_latent['latent_posterior_variance']))
    within_std_map = dict(zip(df_latent['mutation_key'], df_latent['empirical_within_std']))
    
    df['meas_post_var'] = df['mutation_key'].map(latent_var_map).fillna(0.09)
    df['meas_within_std'] = df['mutation_key'].map(within_std_map).fillna(0.30)
    
    # 2. Train Residual Uncertainty Model on Training Universe
    # Target: |e| from Stage 80 backbone
    oof_err_map = dict(zip(df_oof['mutation_key'], np.abs(df_oof['residual_error'])))
    df['abs_residual_obs'] = df['mutation_key'].map(oof_err_map)
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    
    feature_cols = [
        'ensemble_var_disp',
        'state_heterogeneity',
        'structural_relaxation_intensity',
        'delta_contact_occupancy',
        'ensemble_energy_dispersion',
        'meas_within_std',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1'
    ]
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    y_tr_abs_e = df.loc[train_mask, 'abs_residual_obs'].fillna(0.70).values
    
    scaler_unc = StandardScaler()
    X_tr_sc = scaler_unc.fit_transform(X_tr)
    
    reg_unc = Ridge(alpha=20.0, random_state=42)
    reg_unc.fit(X_tr_sc, y_tr_abs_e)
    
    # Predict residual uncertainty across ALL mutations (dev + bench)
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler_unc.transform(X_all)
    pred_res_sigma = np.maximum(0.20, reg_unc.predict(X_all_sc))
    
    # Structural uncertainty: derived from ensemble variance and energy dispersion
    sigma_struct = np.sqrt(np.maximum(0.01, df['ensemble_var_disp'].values * 4.0 + df['ensemble_energy_dispersion'].values * 0.1))
    
    # Measurement uncertainty:
    sigma_meas = np.maximum(0.15, df['meas_within_std'].values)
    
    # Combined Heteroscedastic Total Uncertainty:
    # sigma_total = sqrt(sigma_struct^2 + sigma_meas^2 + pred_res_sigma^2)
    sigma_total = np.sqrt(sigma_struct**2 + sigma_meas**2 + pred_res_sigma**2)
    
    # Uncertainty Index: normalized score in [0, 1]
    # u(x) = 1 - exp(-sigma_total / 1.5)
    u_index = 1.0 - np.exp(-sigma_total / 1.5)
    
    records = []
    for idx, r in df.iterrows():
        records.append({
            "split": r['split'],
            "entry_idx": r['entry_idx'],
            "mutation_key": r['mutation_key'],
            "complex_id": r['complex_id'],
            "pdb_id": r['pdb_id'],
            "wild_type": r['wild_type'],
            "mutant": r['mutant'],
            "sigma_structural": float(sigma_struct[idx]),
            "sigma_measurement": float(sigma_meas[idx]),
            "sigma_residual_predicted": float(pred_res_sigma[idx]),
            "sigma_total": float(sigma_total[idx]),
            "uncertainty_index_u": float(u_index[idx]),
            "confidence_weight_w": float(1.0 / (1.0 + sigma_total[idx]))
        })
        
    df_unc = pd.DataFrame(records)
    out_csv = "results/stage81/STAGE81_UNCERTAINTY_MODEL.csv"
    df_unc.to_csv(out_csv, index=False)
    print(f"  Saved Heteroscedastic Uncertainty Model ({len(df_unc)} rows) -> {out_csv}")
    print(f"  Summary sigma_total: min={df_unc['sigma_total'].min():.4f}, mean={df_unc['sigma_total'].mean():.4f}, max={df_unc['sigma_total'].max():.4f}")

if __name__ == "__main__":
    main()
