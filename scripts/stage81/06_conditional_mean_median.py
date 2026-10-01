"""
Stage 81 - Script 06: Conditional Mean/Median Blending
Learns an uncertainty-dependent blending weight lambda(x) in [0, 1]:
  y_hat(x) = (1 - lambda(x)) * y_hat_median + lambda(x) * y_hat_mean
where lambda(x) = exp(-sigma_total(x)^2 / (2 * sigma_0^2)).
High uncertainty shifts predictions toward the median to prevent catastrophic squared errors,
while low uncertainty enables the conditional mean.
Outputs:
  results/stage81/STAGE81_CONDITIONAL_MEAN_MEDIAN.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.preprocessing import StandardScaler
from scipy.optimize import minimize_scalar

def main():
    print("=== Stage 81 - Step 06: Conditional Mean/Median Blending ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total']], on=['entry_idx', 'split'])
    
    # Merge target on development
    df_tr_subset = df[df['split'] == 'development'].copy()
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    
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
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    y_tr = df.loc[train_mask, 'y_target'].values
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # Fit Conditional Median model: Huber Regressor with tight epsilon (epsilon=1.0)
    model_median = HuberRegressor(epsilon=1.0, alpha=50.0, max_iter=300)
    model_median.fit(X_tr_sc, y_tr)
    
    # Fit Conditional Mean model: Ridge Regressor (alpha=20.0)
    model_mean = Ridge(alpha=20.0, random_state=42)
    model_mean.fit(X_tr_sc, y_tr)
    
    # Predictions across all
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    
    pred_median_all = model_median.predict(X_all_sc)
    pred_mean_all = model_mean.predict(X_all_sc)
    
    # Calibrate sigma_0 on training folds
    sigma_tr = df.loc[train_mask, 'sigma_total'].values
    pred_med_tr = pred_median_all[train_mask]
    pred_mean_tr = pred_mean_all[train_mask]
    
    def blend_loss(s0):
        lam = np.exp(-(sigma_tr ** 2) / (2.0 * (s0 ** 2)))
        p_blend = (1.0 - lam) * pred_med_tr + lam * pred_mean_tr
        return float(np.sum((y_tr - p_blend) ** 2))
        
    res_s0 = minimize_scalar(blend_loss, bounds=(0.2, 5.0), method='bounded')
    optimal_s0 = float(res_s0.x)
    print(f"  Calibrated Optimal Uncertainty Scale sigma_0: {optimal_s0:.4f}")
    
    sigma_all = df['sigma_total'].values
    lambda_all = np.exp(-(sigma_all ** 2) / (2.0 * (optimal_s0 ** 2)))
    pred_blend_all = (1.0 - lambda_all) * pred_median_all + lambda_all * pred_mean_all
    
    df['pred_median'] = pred_median_all
    df['pred_mean'] = pred_mean_all
    df['lambda_uncertainty'] = lambda_all
    df['pred_mean_median_blend'] = pred_blend_all
    
    # Diagnostic on Locked Dev
    y_dev_locked = df.loc[dev_locked_mask, 'y_target'].values
    sse_med = float(np.sum((y_dev_locked - pred_median_all[dev_locked_mask]) ** 2))
    sse_mean = float(np.sum((y_dev_locked - pred_mean_all[dev_locked_mask]) ** 2))
    sse_blend = float(np.sum((y_dev_locked - pred_blend_all[dev_locked_mask]) ** 2))
    
    print("\n  " + "="*70)
    print("  MEAN / MEDIAN BLEND EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Conditional Median Model SSE: {sse_med:8.2f}")
    print(f"    Conditional Mean Model SSE:   {sse_mean:8.2f}")
    print(f"    Uncertainty-Blended SSE:      {sse_blend:8.2f}")
    print(f"    Mean Lambda (Weight on Mean): {lambda_all[dev_locked_mask].mean():.4f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'pred_median', 'pred_mean', 'lambda_uncertainty', 'pred_mean_median_blend'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage81/STAGE81_CONDITIONAL_MEAN_MEDIAN.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Conditional Mean/Median Predictions -> {out_csv}")

if __name__ == "__main__":
    main()
