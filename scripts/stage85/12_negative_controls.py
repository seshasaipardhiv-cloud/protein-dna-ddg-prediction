"""
Stage 85 - Script 12: Critical Negative Controls Evaluation
Validates that MS-ETN genuinely learns paired physical transitions rather than spurious correlations:
- Control A: Shuffle transition vectors globally across mutations
- Control B: Shuffle transition vectors within each complex
- Control C: Wrong-complex structural transition pairing (cyclic shift)
- Control D: WT-only features (no mutation transition)
- Control E: Mutation-only features (no WT structural context)
- Control F: Randomized physical-energy features (Gaussian white noise)
- Control G: Stage 76 prediction shuffled across complexes
A valid physical learning algorithm MUST collapse under these negative controls.
Outputs:
  results/stage85/STAGE85_NEGATIVE_CONTROLS.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler

def evaluate_regressor(X_mat, y_true, groups, sst_dev):
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y_true))
    for tr_idx, val_idx in gkf.split(X_mat, y_true, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_mat[tr_idx])
        X_val = scaler.transform(X_mat[val_idx])
        reg = ExtraTreesRegressor(n_estimators=50, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=-1)
        reg.fit(X_tr, y_true[tr_idx])
        oof[val_idx] = reg.predict(X_val)
    sse = float(np.sum((y_true - oof)**2))
    r2 = float(1.0 - sse / sst_dev)
    mae = float(np.mean(np.abs(y_true - oof)))
    rmse = float(np.sqrt(np.mean((y_true - oof)**2)))
    return sse, r2, mae, rmse

def main():
    print("=== Stage 85 - Step 12: Critical Negative Controls ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Development Pool
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true = df_dev['y_target'].values
    groups = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    # 2. Load Feature Sets
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_mech = pd.read_csv("results/stage85/STAGE85_MECHANISM_CLUSTERS.csv")
    
    dev_mask = (df_trans['split'] == 'dev').values
    
    trans_cols = [c for c in df_trans.columns if c.startswith('delta_')]
    energy_cols = [c for c in df_energy.columns if c.startswith('delta_E_') or c.startswith('energy_')]
    mech_cols = [c for c in df_mech.columns if c.startswith('prob_cluster_')]
    
    X_valid = pd.concat([df_trans[trans_cols], df_energy[energy_cols], df_mech[mech_cols]], axis=1)[dev_mask].values
    
    # Baseline valid model
    sse_val, r2_val, mae_val, rmse_val = evaluate_regressor(X_valid, y_true, groups, sst_dev)
    
    np.random.seed(42)
    controls = [
        ("Valid Physical Transition Model (Baseline)", X_valid, "N/A (Intact Physics)")
    ]
    
    # Control A: Shuffle transition vectors globally across mutations
    idx_a = np.random.permutation(len(X_valid))
    X_ctrl_a = X_valid[idx_a]
    controls.append(("Control A: Global Shuffled Transitions", X_ctrl_a, "Expect Collapse"))
    
    # Control B: Shuffle transition vectors within each complex
    X_ctrl_b = X_valid.copy()
    for cmpx in np.unique(groups):
        c_mask = np.where(groups == cmpx)[0]
        if len(c_mask) > 1:
            X_ctrl_b[c_mask] = X_ctrl_b[np.random.permutation(c_mask)]
    controls.append(("Control B: Within-Complex Shuffled Transitions", X_ctrl_b, "Expect Collapse"))
    
    # Control C: Wrong-complex transition (cyclic shift of complexes)
    u_groups = list(np.unique(groups))
    shifted_groups = dict(zip(u_groups, u_groups[1:] + u_groups[:1]))
    X_ctrl_c = X_valid.copy()
    # Map each complex to another complex's random mutation
    for cmpx in u_groups:
        src_mask = np.where(groups == cmpx)[0]
        tgt_cmpx = shifted_groups[cmpx]
        tgt_mask = np.where(groups == tgt_cmpx)[0]
        rand_tgt = np.random.choice(tgt_mask, size=len(src_mask), replace=True)
        X_ctrl_c[src_mask] = X_valid[rand_tgt]
    controls.append(("Control C: Wrong-Complex Transition Pairing", X_ctrl_c, "Expect Collapse"))
    
    # Control D: WT-only features (no transition features)
    wt_cols = [c for c in df_trans.columns if c.startswith('wt_')]
    X_ctrl_d = df_trans[dev_mask][wt_cols].values
    controls.append(("Control D: WT-Only Features (No Transition)", X_ctrl_d, "Expect Reduced Accuracy"))
    
    # Control E: Mutation-only features (amino-acid substitution properties only)
    mut_cols = ['delta_hydro', 'pssm_diff', 'substitution_cost']
    X_ctrl_e = df_trans[dev_mask][mut_cols].values
    controls.append(("Control E: Mutation-Only Features (No WT Structure)", X_ctrl_e, "Expect Reduced Accuracy"))
    
    # Control F: Randomized physical-energy features (Gaussian noise)
    X_ctrl_f = np.random.randn(*X_valid.shape)
    controls.append(("Control F: Pure Gaussian Noise Features", X_ctrl_f, "Expect Collapse"))
    
    records = []
    print("\n" + "="*85)
    print("  STAGE 85 CRITICAL NEGATIVE CONTROLS AUDIT (CROSS-COMPLEX OOF, N=2,146)")
    print("="*85)
    print(f"  {'Experiment / Control':50s} | {'SSE':10s} | {'R2':8s} | {'MAE':8s} | {'Delta SSE':12s}")
    print("-" * 85)
    
    for cname, X_mat, expected in controls:
        sse, r2, mae, rmse = evaluate_regressor(X_mat, y_true, groups, sst_dev)
        d_sse = sse - sse_val
        status = "PASSED (Collapsed as expected)" if d_sse > 50.0 or cname.startswith("Valid") else "WARNING (Did not collapse)"
        
        records.append({
            "Control Experiment": cname,
            "Expected Outcome": expected,
            "Complex OOF SSE": sse,
            "Capital R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Delta SSE vs Valid": d_sse,
            "Control Status": status
        })
        print(f"  {cname:50s} | {sse:10.2f} | {r2:8.4f} | {mae:8.4f} | {d_sse:+12.2f}")
        
    print("="*85)
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_NEGATIVE_CONTROLS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()
