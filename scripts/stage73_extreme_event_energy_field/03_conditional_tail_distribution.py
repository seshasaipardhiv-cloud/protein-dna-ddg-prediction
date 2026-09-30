"""
Stage 73 - Script 03: Conditional Extreme-Event Distribution Model
Constructs a full conditional distribution model under complete-complex GroupKFold:
  1. P(e > 0) and P(e < 0)
  2. P(|e| >= 1) [elevated residual event]
  3. P(|e| >= 2) [extreme residual event]
  4. P(|e| >= 3) [outlier catastrophe event]
  5. Expected |e| (Huber magnitude model)
  6. Upper and lower quantiles of |e| (Quantile Regressors)
  7. Expected signed residual E[e] = (2*P(e>0) - 1) * E[|e|]
Outputs:
  results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv
  results/stage73/stage73_distribution_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression, HuberRegressor, QuantileRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 73 - Step 03: Conditional Extreme-Event Distribution ===")
    os.makedirs("results/stage73", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    abs_e = np.abs(e_true)
    groups = df_dev['complex_id'].values
    N = len(y_true)
    
    # Event binary indicators
    is_pos = (e_true > 0).astype(int)
    is_ge_1 = (abs_e >= 1.0).astype(int)
    is_ge_2 = (abs_e >= 2.0).astype(int)
    is_ge_3 = (abs_e >= 3.0).astype(int)
    
    phys_features = [
        'hb_sidechain_mut', 'delta_charge', 'wt_charge', 'wt_pI', 'sc_donors_wt',
        'delta_pI', 'delta_donors', 'sc_acceptors_wt', 'mut_sasa', 'contacts_CN',
        'contacts_NN', 'contacts_NO', 'contact_bin_3A', 'delta_acceptors',
        'polar_contacts', 'hb_total', 'hb_sidechain_wt', 'contact_density',
        'total_contacts', 'delta_volume', 'delta_hydropathy', 'blosum62_score',
        'delta_vdw_energy', 'delta_elec_energy'
    ]
    X_phys = df_dev[phys_features].values
    
    gkf = GroupKFold(n_splits=5)
    scaler = StandardScaler()
    
    prob_pos_oof = np.zeros(N)
    prob_ge_1_oof = np.zeros(N)
    prob_ge_2_oof = np.zeros(N)
    prob_ge_3_oof = np.zeros(N)
    exp_mag_oof = np.zeros(N)
    q_low_oof = np.zeros(N)
    q_high_oof = np.zeros(N)
    
    print("  Fitting complete-complex GroupKFold distribution models...")
    for tr_idx, val_idx in gkf.split(X_phys, e_true, groups=groups):
        X_tr = scaler.fit_transform(X_phys[tr_idx])
        X_val = scaler.transform(X_phys[val_idx])
        
        # 1. P(e > 0)
        clf_pos = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(X_tr, is_pos[tr_idx])
        prob_pos_oof[val_idx] = clf_pos.predict_proba(X_val)[:, 1]
        
        # 2. P(|e| >= 1)
        clf_ge1 = LogisticRegression(C=0.1, max_iter=300, random_state=42).fit(X_tr, is_ge_1[tr_idx])
        prob_ge_1_oof[val_idx] = clf_ge1.predict_proba(X_val)[:, 1]
        
        # 3. P(|e| >= 2)
        clf_ge2 = LogisticRegression(C=0.05, max_iter=300, random_state=42).fit(X_tr, is_ge_2[tr_idx])
        prob_ge_2_oof[val_idx] = clf_ge2.predict_proba(X_val)[:, 1]
        
        # 4. P(|e| >= 3)
        clf_ge3 = LogisticRegression(C=0.02, max_iter=300, random_state=42).fit(X_tr, is_ge_3[tr_idx])
        prob_ge_3_oof[val_idx] = clf_ge3.predict_proba(X_val)[:, 1]
        
        # 5. Expected |e|
        huber = HuberRegressor(epsilon=1.35, max_iter=300).fit(X_tr, abs_e[tr_idx])
        exp_mag_oof[val_idx] = np.maximum(huber.predict(X_val), 0.1)
        
        # 6. Lower and upper quantiles (q25 and q90)
        # Using fast linear quantile approximations
        q_low = QuantileRegressor(quantile=0.25, alpha=1.0, solver='highs').fit(X_tr, abs_e[tr_idx])
        q_high = QuantileRegressor(quantile=0.90, alpha=1.0, solver='highs').fit(X_tr, abs_e[tr_idx])
        q_low_oof[val_idx] = np.maximum(q_low.predict(X_val), 0.05)
        q_high_oof[val_idx] = np.maximum(q_high.predict(X_val), q_low_oof[val_idx] + 0.1)
        
    prob_neg_oof = 1.0 - prob_pos_oof
    expected_signed_e = (2.0 * prob_pos_oof - 1.0) * exp_mag_oof
    
    # Save distribution outputs
    df_dist = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(N)],
        "complex_id": df_dev['complex_id'],
        "residual_e_true": e_true,
        "abs_e_true": abs_e,
        "prob_e_positive": prob_pos_oof,
        "prob_e_negative": prob_neg_oof,
        "prob_abs_ge_1": prob_ge_1_oof,
        "prob_abs_ge_2": prob_ge_2_oof,
        "prob_abs_ge_3": prob_ge_3_oof,
        "expected_abs_e": exp_mag_oof,
        "q25_abs_e": q_low_oof,
        "q90_abs_e": q_high_oof,
        "expected_signed_e": expected_signed_e
    })
    
    out_csv = "results/stage73/STAGE73_RESIDUAL_DISTRIBUTION.csv"
    df_dist.to_csv(out_csv, index=False)
    print(f"  Saved conditional distribution: {out_csv}")
    
    # Accuracy and calibration metrics
    sign_acc = float(np.mean((prob_pos_oof >= 0.5) == is_pos))
    corr_e = float(np.corrcoef(e_true, expected_signed_e)[0, 1])
    ge2_brier = float(np.mean((prob_ge_2_oof - is_ge_2)**2))
    
    print(f"  Directional Sign Accuracy: {sign_acc*100:.2f}%")
    print(f"  Expected Residual Correlation with e_true: {corr_e:+.4f}")
    print(f"  P(|e|>=2) Brier Score: {ge2_brier:.4f}")
    
    metrics = {
        "n_samples": N,
        "sign_accuracy": sign_acc,
        "expected_residual_correlation": corr_e,
        "extreme_p_ge2_brier_score": ge2_brier,
        "mean_predicted_prob_ge1": float(np.mean(prob_ge_1_oof)),
        "mean_predicted_prob_ge2": float(np.mean(prob_ge_2_oof)),
        "mean_predicted_prob_ge3": float(np.mean(prob_ge_3_oof))
    }
    with open("results/stage73/stage73_distribution_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
