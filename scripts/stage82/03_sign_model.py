"""
Stage 82 - Script 03: Residual Sign Classification Model (P(e > 0 | X))
Trains a calibrated probabilistic classifier to predict the direction of residual error sign(e).
Trained strictly on non-benchmark training complexes.
Outputs:
  results/stage82/STAGE82_SIGN_MODEL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, brier_score_loss

def main():
    print("=== Stage 82 - Step 03: Residual Sign Classification Model ===")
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
    df['sign_binary'] = (df['e_baseline'] > 0).astype(int)
    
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
    
    # Train only on training mutations with meaningful signal (|e| >= 0.3) to avoid fitting noise
    sig_train_mask = train_mask & (np.abs(df['e_baseline'].fillna(0.0)) >= 0.3)
    
    X_tr = df.loc[sig_train_mask, feature_cols].fillna(0.0).values
    y_tr = df.loc[sig_train_mask, 'sign_binary'].values
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    base_clf = LogisticRegression(C=0.5, random_state=42)
    cal_clf = CalibratedClassifierCV(estimator=base_clf, method='sigmoid', cv=3)
    cal_clf.fit(X_tr_sc, y_tr)
    
    # Predict across ALL rows
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    
    p_pos = cal_clf.predict_proba(X_all_sc)[:, 1]
    pred_sign = np.where(p_pos >= 0.5, 1.0, -1.0)
    sign_margin = np.abs(2.0 * p_pos - 1.0)
    
    df['p_positive_residual'] = p_pos
    df['predicted_residual_sign'] = pred_sign
    df['sign_confidence_margin'] = sign_margin
    
    # Evaluate on Locked Dev Cohort
    y_locked = df.loc[dev_locked_mask, 'sign_binary'].values
    p_locked = p_pos[dev_locked_mask]
    pred_s_locked = pred_sign[dev_locked_mask]
    
    acc_locked = accuracy_score(y_locked, pred_s_locked > 0)
    auc_locked = roc_auc_score(y_locked, p_locked)
    brier_locked = brier_score_loss(y_locked, p_locked)
    
    print("\n  " + "="*70)
    print("  RESIDUAL SIGN CLASSIFICATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Sign Accuracy:     {acc_locked*100:.2f}%")
    print(f"    ROC-AUC:           {auc_locked:.4f}")
    print(f"    Brier Score:       {brier_locked:.4f}")
    print(f"    Mean Sign Margin:  {sign_margin[dev_locked_mask].mean():.4f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'p_positive_residual', 'predicted_residual_sign',
        'sign_confidence_margin'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage82/STAGE82_SIGN_MODEL.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Residual Sign Model ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
