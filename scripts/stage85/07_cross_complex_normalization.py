"""
Stage 85 - Script 07: Cross-Complex Normalization Strategies Evaluation
Evaluates 3 normalization schemes strictly inside cross-complex GroupKFold folds on the development pool:
1. Global Training-Fold Standardization:
   z = (x - mu_train) / sigma_train
2. WT-Complex-Relative Normalization:
   z = (x - mu_complex) / sigma_train
3. Local-Interface-Relative Normalization:
   x_norm = x / (1.0 + contact_density)
Selects the optimal strategy based on lowest cross-complex OOF SSE.
Outputs:
  results/stage85/STAGE85_NORMALIZATION_EVAL.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 85 - Step 07: Cross-Complex Normalization Evaluation ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Development Pool and Physical Transition Features
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true = df_dev['y_target'].values
    groups = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    
    dev_mask = (df_trans['split'] == 'dev').values
    
    # Feature columns for normalization testing:
    e_cols = [c for c in df_energy.columns if c.startswith('delta_E_') or c.startswith('energy_')]
    X_raw = df_energy[dev_mask][e_cols].values
    contact_density = df_trans[dev_mask]['wt_contact_density'].values
    complex_ids = df_trans[dev_mask]['complex_id'].values
    
    gkf = GroupKFold(n_splits=5)
    
    # Strategy 1: Global Training-Fold Normalization
    oof_1 = np.zeros(len(y_true))
    for tr_idx, val_idx in gkf.split(X_raw, y_true, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_raw[tr_idx])
        X_val = scaler.transform(X_raw[val_idx])
        reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
        reg.fit(X_tr, y_true[tr_idx])
        oof_1[val_idx] = reg.predict(X_val)
    sse_1 = float(np.sum((y_true - oof_1)**2))
    r2_1 = float(1.0 - sse_1 / sst_dev)
    mae_1 = float(np.mean(np.abs(y_true - oof_1)))
    
    # Strategy 2: WT-Complex-Relative Normalization
    oof_2 = np.zeros(len(y_true))
    for tr_idx, val_idx in gkf.split(X_raw, y_true, groups=groups):
        # Compute complex means on training fold only
        df_tr = pd.DataFrame(X_raw[tr_idx], columns=e_cols)
        df_tr['complex_id'] = complex_ids[tr_idx]
        cmpx_means = df_tr.groupby('complex_id').mean().to_dict(orient='index')
        global_mean = df_tr[e_cols].mean().values
        
        # Center training
        X_tr_c = np.zeros_like(X_raw[tr_idx])
        for i_loc, r_idx in enumerate(tr_idx):
            cid = complex_ids[r_idx]
            mu = [cmpx_means[cid][col] for col in e_cols] if cid in cmpx_means else global_mean
            X_tr_c[i_loc] = X_raw[r_idx] - mu
            
        # Center val using training fold complex means
        X_val_c = np.zeros_like(X_raw[val_idx])
        for i_loc, r_idx in enumerate(val_idx):
            cid = complex_ids[r_idx]
            mu = [cmpx_means[cid][col] for col in e_cols] if cid in cmpx_means else global_mean
            X_val_c[i_loc] = X_raw[r_idx] - mu
            
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr_c)
        X_val_s = scaler.transform(X_val_c)
        reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
        reg.fit(X_tr_s, y_true[tr_idx])
        oof_2[val_idx] = reg.predict(X_val_s)
    sse_2 = float(np.sum((y_true - oof_2)**2))
    r2_2 = float(1.0 - sse_2 / sst_dev)
    mae_2 = float(np.mean(np.abs(y_true - oof_2)))
    
    # Strategy 3: Local-Interface-Relative Normalization
    X_local = X_raw / (1.0 + contact_density[:, None])
    oof_3 = np.zeros(len(y_true))
    for tr_idx, val_idx in gkf.split(X_local, y_true, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_local[tr_idx])
        X_val = scaler.transform(X_local[val_idx])
        reg = RidgeCV(alphas=np.logspace(-2, 4, 20))
        reg.fit(X_tr, y_true[tr_idx])
        oof_3[val_idx] = reg.predict(X_val)
    sse_3 = float(np.sum((y_true - oof_3)**2))
    r2_3 = float(1.0 - sse_3 / sst_dev)
    mae_3 = float(np.mean(np.abs(y_true - oof_3)))
    
    results = [
        {"Strategy": "Strategy 1: Global Training-Fold Standardization", "Complex OOF SSE": sse_1, "Capital R2": r2_1, "MAE": mae_1},
        {"Strategy": "Strategy 2: WT-Complex-Relative Normalization", "Complex OOF SSE": sse_2, "Capital R2": r2_2, "MAE": mae_2},
        {"Strategy": "Strategy 3: Local-Interface-Relative Normalization", "Complex OOF SSE": sse_3, "Capital R2": r2_3, "MAE": mae_3}
    ]
    
    print("\n  CROSS-COMPLEX NORMALIZATION STRATEGY COMPARISON:")
    for r in results:
        print(f"    {r['Strategy']:55s} | SSE = {r['Complex OOF SSE']:8.2f} | R2 = {r['Capital R2']:7.4f} | MAE = {r['MAE']:6.4f}")
        
    best_strat = min(results, key=lambda x: x['Complex OOF SSE'])
    print(f"\n  Optimal Normalization Scheme: {best_strat['Strategy']}")
    
    df_eval = pd.DataFrame(results)
    out_csv = "results/stage85/STAGE85_NORMALIZATION_EVAL.csv"
    df_eval.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()
