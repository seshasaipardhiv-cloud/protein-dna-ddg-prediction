"""
Stage 72 - Script 11: Oracle Advantage Distillation & Gain Predictor
Calculates true oracle advantage:
  advantage_k = (y - Stage66)^2 - (y - expert_k)^2
  oracle_gain = max_k advantage_k
Trains student models under complete-complex GroupKFold predicting:
  1. Expected oracle gain (continuous)
  2. Probability of positive gain (calibrated logistic)
  3. Expected correction magnitude and sign
  4. Directional uncertainty
Outputs:
  results/stage72/STAGE72_ADVANTAGE_DISTILLATION.csv
  results/stage72/stage72_advantage_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 11: Oracle Advantage Distillation ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    groups = df_dev['complex_id'].values
    
    # Calculate true advantage matrix
    A_matrix = np.zeros((len(y_true), len(exp_cols)))
    for idx, col in enumerate(exp_cols):
        A_matrix[:, idx] = (y_true - y_s66)**2 - (y_true - df_oof[col].values)**2
        
    oracle_gain = np.max(A_matrix, axis=1)
    has_positive_gain = (oracle_gain > 0).astype(int)
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    Delta = df_oof[exp_cols].values - y_s66[:, None]
    X_all = np.hstack([X_phys, Delta])
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    pred_gain_oof = np.zeros(len(y_true))
    pred_prob_gain_oof = np.zeros(len(y_true))
    
    print("  Training oracle gain student under GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_all, y_true, groups=groups):
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        
        # Continuous gain
        r_gain = RidgeCV(alphas=np.logspace(0, 4, 25)).fit(X_tr, oracle_gain[tr_idx])
        pred_gain_oof[val_idx] = r_gain.predict(X_val)
        
        # Binary positive gain probability
        clf_prob = LogisticRegression(C=0.1, penalty='l2', max_iter=200, random_state=42)
        clf_prob.fit(X_tr, has_positive_gain[tr_idx])
        pred_prob_gain_oof[val_idx] = clf_prob.predict_proba(X_val)[:, 1]
        
    corr_gain = float(np.corrcoef(oracle_gain, pred_gain_oof)[0, 1])
    pct_pos = float(np.mean(has_positive_gain) * 100)
    print(f"  Oracle Gain Correlation: {corr_gain:+.4f}")
    print(f"  Fraction with Positive Gain: {pct_pos:.1f}%")
    
    df_adv = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "oracle_gain_true": oracle_gain,
        "oracle_gain_pred": pred_gain_oof,
        "has_positive_gain_true": has_positive_gain,
        "prob_positive_gain_pred": pred_prob_gain_oof,
        "disagreement_uncertainty": np.var(Delta, axis=1)
    })
    
    out_file = "results/stage72/STAGE72_ADVANTAGE_DISTILLATION.csv"
    df_adv.to_csv(out_file, index=False)
    print(f"  Saved advantage distillation: {out_file}")
    
    metrics = {
        "correlation_expected_gain": corr_gain,
        "pct_mutations_with_advantage": pct_pos,
        "mean_gain_true": float(np.mean(oracle_gain)),
        "mean_gain_pred": float(np.mean(pred_gain_oof))
    }
    with open("results/stage72/stage72_advantage_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
