"""
Stage 81 - Script 04: Calibrated Tail Probability & Composite Evidence
Models the probability of large residual events (|e| >= 2.0) using multi-evidence agreement:
  - structural relaxation intensity
  - ensemble coordinate variance
  - heteroscedastic total uncertainty
  - thermodynamic energy conflict
  - archetype consistency
Outputs:
  results/stage81/STAGE81_TAIL_PROBABILITY.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, brier_score_loss

def main():
    print("=== Stage 81 - Step 04: Calibrated Tail Probability Modeling ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    
    # Merge features
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    
    # Residual target from Stage 80 backbone
    oof_err_map = dict(zip(df_oof['mutation_key'], np.abs(df_oof['residual_error'])))
    df['abs_res_backbone'] = df['mutation_key'].map(oof_err_map)
    df['event_tail_ge_2'] = (df['abs_res_backbone'] >= 2.0).astype(int)
    
    # Training mask: development training complexes ONLY (excluding locked dev)
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    feature_cols = [
        'structural_relaxation_intensity',
        'ensemble_var_disp',
        'state_heterogeneity',
        'delta_e_wt_to_mut',
        'ensemble_energy_dispersion',
        'sigma_total',
        'uncertainty_index_u',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1'
    ]
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    y_tr = df.loc[train_mask, 'event_tail_ge_2'].values
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # Train Calibrated Logistic Classifier
    base_clf = LogisticRegression(C=0.5, class_weight='balanced', random_state=42)
    cal_clf = CalibratedClassifierCV(estimator=base_clf, method='sigmoid', cv=3)
    cal_clf.fit(X_tr_sc, y_tr)
    
    # Predict probabilities for all rows
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    
    p_tail = cal_clf.predict_proba(X_all_sc)[:, 1]
    
    # Composite Multi-Evidence Tail Confidence (Part 19):
    # Requires tail probability to be high AND uncertainty index not to be extreme
    # Confidence = P_tail * (1 - 0.5 * u(x))
    tail_confidence = p_tail * (1.0 - 0.5 * df['uncertainty_index_u'].values)
    
    df['p_tail_calibrated'] = p_tail
    df['tail_confidence'] = tail_confidence
    
    # Evaluate on Locked Dev Cohort
    auc_locked = roc_auc_score(df.loc[dev_locked_mask, 'event_tail_ge_2'], p_tail[dev_locked_mask])
    brier_locked = brier_score_loss(df.loc[dev_locked_mask, 'event_tail_ge_2'], p_tail[dev_locked_mask])
    
    print("\n  " + "="*70)
    print("  CALIBRATED TAIL PROBABILITY (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    ROC-AUC (|e| >= 2.0):    {auc_locked:.4f}")
    print(f"    Brier Loss:              {brier_locked:.4f}")
    print(f"    Mean P(Tail):            {p_tail[dev_locked_mask].mean():.4f}")
    print(f"    Mean Tail Confidence:    {tail_confidence[dev_locked_mask].mean():.4f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'p_tail_calibrated', 'tail_confidence'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage81/STAGE81_TAIL_PROBABILITY.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Calibrated Tail Probabilities -> {out_csv}")

if __name__ == "__main__":
    main()
