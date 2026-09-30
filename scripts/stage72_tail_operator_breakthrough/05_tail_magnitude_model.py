"""
Stage 72 - Script 05: Extreme-Error Magnitude Model
Builds robust models for expected tail magnitude:
  E[|e| | tail, structure, mutation]
Evaluates:
  1. HuberRegressor (outlier-robust M-estimation)
  2. Sample-Reweighted Ridge regression (proportional to residual scale)
  3. Ordinary Ridge baseline
Evaluated strictly under complete-complex GroupKFold.
Outputs:
  results/stage72/stage72_tail_magnitude_predictions.csv
  results/stage72/stage72_tail_magnitude_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 72 - Step 05: Extreme-Error Magnitude Model ===")
    os.makedirs("results/stage72", exist_ok=True)
    
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    exp_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    y_true = df_dev['y_true'].values
    y_s66 = df_dev['y_stage66'].values
    e_true = y_true - y_s66
    abs_e = np.abs(e_true)
    groups = df_dev['complex_id'].values
    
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
    
    pred_mag_huber = np.zeros(len(abs_e))
    pred_mag_reweighted = np.zeros(len(abs_e))
    pred_mag_ridge = np.zeros(len(abs_e))
    
    print("  Fitting tail magnitude estimators under GroupKFold...")
    for tr_idx, val_idx in gkf.split(X_all, abs_e, groups=groups):
        X_tr = scaler.fit_transform(X_all[tr_idx])
        X_val = scaler.transform(X_all[val_idx])
        
        # 1. Huber Regressor
        huber = HuberRegressor(epsilon=1.35, max_iter=300, alpha=1.0)
        huber.fit(X_tr, abs_e[tr_idx])
        pred_mag_huber[val_idx] = np.maximum(0.2, huber.predict(X_val))
        
        # 2. Reweighted Ridge
        weights_tr = 1.0 + abs_e[tr_idx] / (np.mean(abs_e[tr_idx]) + 1e-4)
        ridge_w = RidgeCV(alphas=np.logspace(1, 4, 25)).fit(X_tr, abs_e[tr_idx], sample_weight=weights_tr)
        pred_mag_reweighted[val_idx] = np.maximum(0.2, ridge_w.predict(X_val))
        
        # 3. Standard Ridge
        ridge_std = RidgeCV(alphas=np.logspace(1, 4, 25)).fit(X_tr, abs_e[tr_idx])
        pred_mag_ridge[val_idx] = np.maximum(0.2, ridge_std.predict(X_val))
        
    corr_huber = float(np.corrcoef(abs_e, pred_mag_huber)[0, 1])
    corr_rew = float(np.corrcoef(abs_e, pred_mag_reweighted)[0, 1])
    corr_ridge = float(np.corrcoef(abs_e, pred_mag_ridge)[0, 1])
    
    print(f"  Huber Magnitude Corr:      {corr_huber:+.4f}")
    print(f"  Reweighted Magnitude Corr: {corr_rew:+.4f}")
    print(f"  Standard Ridge Corr:       {corr_ridge:+.4f}")
    
    df_tail = pd.read_csv("results/stage72/STAGE72_TAIL_ANALYSIS.csv")
    is_tail = df_tail['is_tail_true'].values == 1
    
    mean_tail_true = float(np.mean(abs_e[is_tail]))
    mean_tail_pred_rew = float(np.mean(pred_mag_reweighted[is_tail]))
    print(f"  Actual mean |e| on tails:    {mean_tail_true:.4f} kcal/mol")
    print(f"  Predicted mean |e| on tails: {mean_tail_pred_rew:.4f} kcal/mol")
    
    df_mag = pd.DataFrame({
        "mutation_id": df_dev['canon_key'] if 'canon_key' in df_dev.columns else [f"dev_{i}" for i in range(len(df_dev))],
        "complex_id": df_dev['complex_id'],
        "actual_abs_e": abs_e,
        "pred_mag_huber": pred_mag_huber,
        "pred_mag_reweighted": pred_mag_reweighted,
        "pred_mag_ridge": pred_mag_ridge,
        "is_tail": is_tail
    })
    
    out_file = "results/stage72/stage72_tail_magnitude_predictions.csv"
    df_mag.to_csv(out_file, index=False)
    print(f"  Saved magnitude predictions: {out_file}")
    
    metrics = {
        "corr_huber": corr_huber,
        "corr_reweighted": corr_rew,
        "corr_ridge": corr_ridge,
        "mean_tail_true_magnitude": mean_tail_true,
        "mean_tail_pred_magnitude": mean_tail_pred_rew
    }
    with open("results/stage72/stage72_tail_magnitude_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
