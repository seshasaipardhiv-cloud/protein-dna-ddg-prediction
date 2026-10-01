"""
Stage 82 - Script 02: Expected SSE-Gain Modeling (Gain = 2ec - c^2)
Formulates the exact mathematical value function for error correction:
  Delta SSE = c^2 - 2ec
  Gain = -Delta SSE = 2ec - c^2
Under sign uncertainty with probability p_sign = P(sign(c) == sign(e)):
  E[Gain | X] = (2 * p_sign - 1) * 2 * |c| * |mu_e| - c^2
Guarantees that corrections are only applied when expected gain is strictly positive.
Outputs:
  results/stage82/STAGE82_EXPECTED_SSE_GAIN.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 82 - Step 02: Expected SSE-Gain Modeling ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_risk = pd.read_csv("results/stage82/STAGE82_ERROR_RISK.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    
    # Merge features
    df = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_risk[['entry_idx', 'split', 'predicted_error_risk_se']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tail[['entry_idx', 'split', 'y_baseline']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['e_baseline'] = df['y_target'] - df['y_baseline']
    
    feature_cols = [
        'rmsd_raw_relaxed',
        'structural_relaxation_intensity',
        'ensemble_mean_disp',
        'ensemble_var_disp',
        'state_heterogeneity',
        'clash_relief',
        'contact_occupancy_wt',
        'delta_contact_occupancy',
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
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    X_tr = df.loc[train_mask, feature_cols].fillna(0.0).values
    e_tr = df.loc[train_mask, 'e_baseline'].fillna(0.0).values
    
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    
    # 2. Train Residual Predictor mu_e = E[e | X]
    reg_e = Ridge(alpha=50.0, random_state=42)
    reg_e.fit(X_tr_sc, e_tr)
    
    # 3. Train Sign Classifier P(e > 0 | X)
    y_sign_tr = (e_tr > 0).astype(int)
    clf_sign = LogisticRegression(C=0.5, random_state=42)
    clf_sign.fit(X_tr_sc, y_sign_tr)
    
    # Predict across ALL rows
    X_all = df[feature_cols].fillna(0.0).values
    X_all_sc = scaler.transform(X_all)
    
    pred_mu_e = reg_e.predict(X_all_sc)
    p_pos = clf_sign.predict_proba(X_all_sc)[:, 1]
    
    # Probability that predicted sign matches true sign:
    # If pred_mu_e >= 0, p_sign = p_pos; if pred_mu_e < 0, p_sign = 1 - p_pos
    p_sign_correct = np.where(pred_mu_e >= 0, p_pos, 1.0 - p_pos)
    
    # Candidate correction: scaled by uncertainty and sign confidence
    # c = pred_mu_e * (2 * p_sign_correct - 1) / (1 + 0.1 * sigma_total)
    confidence_scale = np.maximum(0.0, 2.0 * p_sign_correct - 1.0)
    u_damp = 1.0 / (1.0 + 0.2 * df['sigma_total'].values)
    cand_c = pred_mu_e * confidence_scale * u_damp
    
    # Theoretical Expected Gain:
    # E[Gain | X] = (2 * p_sign - 1) * 2 * |c| * |mu_e| - c^2
    exp_gain = (2.0 * p_sign_correct - 1.0) * 2.0 * np.abs(cand_c) * np.abs(pred_mu_e) - (cand_c ** 2)
    
    df['candidate_correction_c'] = cand_c
    df['p_sign_confidence'] = p_sign_correct
    df['expected_sse_gain'] = exp_gain
    df['should_intervene'] = (exp_gain > 0.05).astype(int)
    
    # Realized Gain on Locked Dev Cohort:
    # Realized Gain = 2 * e_true * c - c^2
    e_locked = df.loc[dev_locked_mask, 'e_baseline'].values
    c_locked = cand_c[dev_locked_mask]
    realized_gain_locked = 2.0 * e_locked * c_locked - (c_locked ** 2)
    
    df_locked_sub = df[dev_locked_mask].copy()
    intervene_mask = (df_locked_sub['should_intervene'] == 1).values
    
    total_realized_gain = float(np.sum(realized_gain_locked))
    selective_gain = float(np.sum(realized_gain_locked[intervene_mask]))
    
    print("\n  " + "="*75)
    print("  EXPECTED SSE GAIN EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*75)
    print(f"    Mean Predicted Expected Gain:      {exp_gain[dev_locked_mask].mean():+.4f}")
    print(f"    Total Realized Gain (All Muts):    {total_realized_gain:+.2f} SSE points")
    print(f"    Total Realized Gain (Selective):   {selective_gain:+.2f} SSE points")
    print(f"    Intervention Rate:                 {intervene_mask.sum()} / {len(df_locked_sub)} ({intervene_mask.mean()*100:.1f}%)")
    print(f"    Intervention Win Rate:             {(realized_gain_locked[intervene_mask] > 0).mean()*100:.1f}%")
    print("  " + "="*75 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'candidate_correction_c', 'p_sign_confidence',
        'expected_sse_gain', 'should_intervene'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage82/STAGE82_EXPECTED_SSE_GAIN.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Expected SSE Gain Table ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
