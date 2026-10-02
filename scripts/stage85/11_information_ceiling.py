"""
Stage 85 - Script 11: Information-Ceiling Test (Cumulative Physics Increment)
Evaluates the 5 cumulative experiments specified in Section 13:
- Experiment 1: Stage 76 prediction only (frozen prior)
- Experiment 2: Transition features only (pure physical transition model)
- Experiment 3: Stage 76 + Transition features (unrestricted transport)
- Experiment 4: Stage 76 + Transition + Consistency (physically consistent transport)
- Experiment 5: Stage 76 + Transition + Consistency + Conformer Uncertainty (full MS-ETN)
Calculates cross-complex GroupKFold OOF SSE and incremental Delta SSE at each stage.
Outputs:
  results/stage85/STAGE85_INFORMATION_CEILING.csv
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

def main():
    print("=== Stage 85 - Step 11: Information-Ceiling Cumulative Experiments ===")
    os.makedirs("results/stage85", exist_ok=True)
    
    # 1. Load Development Pool
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    y_true = df_dev['y_target'].values
    y_s76 = df_dev['y_stage76'].values
    groups = df_dev['complex_id'].values
    sst_dev = float(np.sum((y_true - np.mean(y_true))**2))
    
    # 2. Load Feature Sets
    df_trans = pd.read_csv("results/stage85/STAGE85_TRANSITION_DATASET.csv")
    df_energy = pd.read_csv("results/stage85/STAGE85_ENERGY_TRANSITIONS.csv")
    df_mech = pd.read_csv("results/stage85/STAGE85_MECHANISM_CLUSTERS.csv")
    df_cons = pd.read_csv("results/stage85/STAGE85_CONSISTENCY.csv")
    df_conf = pd.read_csv("results/stage85/STAGE85_CONFORMER_STATS.csv")
    df_prior = pd.read_csv("results/stage85/STAGE85_STAGE76_PRIOR_DECOMP.csv")
    
    dev_mask = (df_trans['split'] == 'dev').values
    
    trans_cols = [c for c in df_trans.columns if c.startswith('delta_')]
    energy_cols = [c for c in df_energy.columns if c.startswith('delta_E_') or c.startswith('energy_')]
    mech_cols = [c for c in df_mech.columns if c.startswith('prob_cluster_')]
    
    X_trans = pd.concat([df_trans[trans_cols], df_energy[energy_cols], df_mech[mech_cols]], axis=1)[dev_mask].values
    
    cons_dev = df_cons[dev_mask]['physical_transition_consistency'].values
    conf_dev = df_conf[dev_mask]['conformer_reliability_factor'].values
    s76_mod_dev = df_prior[dev_mask]['s76_evidence_modulated'].values
    
    gkf = GroupKFold(n_splits=5)
    
    # Fit transition regressor cross-complex
    raw_oof_trans = np.zeros(len(y_true))
    raw_oof_direct = np.zeros(len(y_true))
    
    for tr_idx, val_idx in gkf.split(X_trans, y_true, groups=groups):
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X_trans[tr_idx])
        X_val = scaler.transform(X_trans[val_idx])
        
        # Direct model
        reg_dir = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=-1)
        reg_dir.fit(X_tr, y_true[tr_idx])
        raw_oof_direct[val_idx] = reg_dir.predict(X_val)
        
        # Residual transport model
        reg_trans = ExtraTreesRegressor(n_estimators=100, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=-1)
        reg_trans.fit(X_tr, y_true[tr_idx] - s76_mod_dev[tr_idx])
        raw_oof_trans[val_idx] = reg_trans.predict(X_val)
        
    # Experiment 1: Stage 76 only
    pred_1 = y_s76
    # Experiment 2: Transition features only
    pred_2 = raw_oof_direct
    # Experiment 3: Stage 76 + Transition features (unrestricted)
    pred_3 = s76_mod_dev + 0.30 * raw_oof_trans
    # Experiment 4: Stage 76 + Transition + Consistency
    pred_4 = s76_mod_dev + 0.30 * raw_oof_trans * cons_dev
    # Experiment 5: Stage 76 + Transition + Consistency + Conformer Uncertainty (Full MS-ETN)
    pred_5 = s76_mod_dev + 0.30 * raw_oof_trans * cons_dev * conf_dev
    
    experiments = [
        ("Experiment 1: Stage 76 Prediction Only", pred_1),
        ("Experiment 2: Transition Features Only", pred_2),
        ("Experiment 3: Stage 76 + Transition Features (Unrestricted)", pred_3),
        ("Experiment 4: Stage 76 + Transition + Consistency", pred_4),
        ("Experiment 5: Stage 76 + Trans + Consistency + Conformer (MS-ETN)", pred_5)
    ]
    
    records = []
    print("\n" + "="*85)
    print("  STAGE 85 INFORMATION-CEILING EXPERIMENT (CROSS-COMPLEX OOF, N=2,146)")
    print("="*85)
    print(f"  {'Experiment Configuration':60s} | {'SSE':10s} | {'R2':8s} | {'MAE':8s} | {'Incr Delta':12s}")
    print("-" * 85)
    
    prev_sse = None
    for ename, p in experiments:
        sse = float(np.sum((y_true - p)**2))
        r2 = float(1.0 - sse / sst_dev)
        mae = float(np.mean(np.abs(y_true - p)))
        rmse = float(np.sqrt(np.mean((y_true - p)**2)))
        d_incr = float(sse - prev_sse) if prev_sse is not None else 0.0
        prev_sse = sse
        
        records.append({
            "Experiment": ename,
            "Complex OOF SSE": sse,
            "Capital R2": r2,
            "MAE": mae,
            "RMSE": rmse,
            "Incremental Delta SSE": d_incr
        })
        print(f"  {ename:60s} | {sse:10.2f} | {r2:8.4f} | {mae:8.4f} | {d_incr:+12.2f}")
        
    print("="*85)
    df_out = pd.DataFrame(records)
    out_csv = "results/stage85/STAGE85_INFORMATION_CEILING.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved {out_csv}")

if __name__ == '__main__':
    main()
