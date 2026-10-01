"""
Stage 80 - Script 08: Extreme-Event Tail Learning
Trains extreme-event models on the training complexes (strictly excluding locked dev & benchmark):
  - Predicts probability of extreme event P(|e| >= 2.0) and P(|e| >= 3.0)
  - Predicts event sign sign(e)
  - Predicts expected magnitude conditional on event |e|
Without arbitrary clipping caps (+/- 0.1/0.15/0.25).
Outputs:
  results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, brier_score_loss, mean_squared_error

def main():
    print("=== Stage 80 - Step 08: Extreme-Event Tail Learning ===")
    os.makedirs("results/stage80", exist_ok=True)
    
    # 1. Load Features and Targets
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    df_thermo = pd.read_csv("results/stage80/STAGE80_THERMODYNAMIC_PROXY.csv")
    df_arch = pd.read_csv("results/stage80/STAGE80_ARCHETYPE_ASSIGNMENTS.csv")
    df_ssl = pd.read_csv("results/stage80/STAGE80_SELF_SUPERVISED_EMBEDDINGS.csv")
    
    # Also load Stage 78 development & benchmark baseline predictions
    s78_dev_file = "results/stage78/stage78_development_only.parquet"
    s78_bench_file = "data/stage78_secure_benchmark/benchmark_features.parquet"
    
    df_s78_dev = pd.read_parquet(s78_dev_file)
    df_s78_bench = pd.read_parquet(s78_bench_file)
    
    # Merge all physical descriptors
    df_master = pd.merge(df_dyn, df_thermo[['entry_idx', 'split', 'delta_e_vdw', 'delta_e_coul', 'delta_e_solvation', 'delta_e_dna_deformation', 'delta_e_raw_to_relaxed', 'delta_e_wt_to_mut', 'ensemble_energy_dispersion', 'thermodynamic_free_energy_proxy_F']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_arch[['entry_idx', 'split', 'archetype_id']], on=['entry_idx', 'split'])
    df_master = pd.merge(df_master, df_ssl[['entry_idx', 'split', 'ssl_latent_0', 'ssl_latent_1', 'ssl_latent_2', 'ssl_latent_3']], on=['entry_idx', 'split'])
    
    # Assign baseline predictions y_stage76_baseline
    bench_baseline = dict(zip(df_s78_bench['entry_idx'], df_s78_bench['y_stage76_baseline']))
    
    # For dev, map baseline from Stage 78 if present, else use calibrated thermodynamic proxy
    dev_baseline_map = {}
    for _, r in df_s78_dev.iterrows():
        p = str(r['complex_id'])
        w = r['wild_type']
        m = r['mutant']
        dev_baseline_map[(p, w, m)] = float(r['y_stage76_baseline'])
        
    y_base = []
    y_target = []
    for idx, r in df_master.iterrows():
        split = r['split']
        e_idx = r['entry_idx']
        if split == 'benchmark':
            y_base.append(bench_baseline.get(e_idx, 0.0))
            y_target.append(np.nan)
        else:
            p = str(r['pdb_id'])
            w = r['wild_type']
            m = r['mutant']
            base_val = dev_baseline_map.get((p, w, m), None)
            if base_val is None:
                # Approximate baseline from thermodynamic proxy
                base_val = float(np.clip(r['delta_e_wt_to_mut'] * 0.15, -3.5, 3.5))
            y_base.append(base_val)
            
            # Target from Latent targets (Model D: hierarchical debiased)
            lat_row = df_latent[df_latent['mutation_key'] == r['mutation_key']]
            if len(lat_row) > 0:
                y_target.append(float(lat_row.iloc[0]['target_model_d_hierarchical']))
            else:
                y_target.append(0.0)
                
    df_master['y_baseline'] = y_base
    df_master['y_target'] = y_target
    df_master['residual_e'] = df_master['y_target'] - df_master['y_baseline']
    
    # Define extreme events: |e| >= 2.0 and |e| >= 3.0
    df_master['event_ge_2'] = (df_master['residual_e'].abs() >= 2.0).astype(int)
    df_master['event_ge_3'] = (df_master['residual_e'].abs() >= 3.0).astype(int)
    df_master['event_sign'] = np.sign(df_master['residual_e'].values)
    
    # Feature columns for tail model
    tail_feature_cols = [
        'ensemble_var_disp',
        'state_heterogeneity',
        'structural_relaxation_intensity',
        'delta_e_wt_to_mut',
        'delta_e_raw_to_relaxed',
        'ensemble_energy_dispersion',
        'thermodynamic_free_energy_proxy_F',
        'delta_e_dna_deformation',
        'delta_e_solvation',
        'archetype_id',
        'ssl_latent_0',
        'ssl_latent_1',
        'ssl_latent_2',
        'ssl_latent_3'
    ]
    
    # Strict training mask: development ONLY, excluding locked dev complexes (is_locked_dev == 0)
    train_mask = (df_master['split'] == 'development') & (df_master['is_locked_dev'] == 0)
    dev_eval_mask = (df_master['split'] == 'development') & (df_master['is_locked_dev'] == 1)
    
    X_train = df_master.loc[train_mask, tail_feature_cols].fillna(0.0).values
    y_event2_train = df_master.loc[train_mask, 'event_ge_2'].values
    y_event3_train = df_master.loc[train_mask, 'event_ge_3'].values
    y_res_train = df_master.loc[train_mask, 'residual_e'].values
    
    scaler_tail = StandardScaler()
    X_train_scaled = scaler_tail.fit_transform(X_train)
    
    print(f"  Training Extreme-Event Models on {len(X_train)} training mutations:")
    print(f"    |e| >= 2.0 event count: {y_event2_train.sum()} ({y_event2_train.mean()*100:.1f}%)")
    print(f"    |e| >= 3.0 event count: {y_event3_train.sum()} ({y_event3_train.mean()*100:.1f}%)")
    
    # 1. Probability of event |e| >= 2.0
    clf_event2 = LogisticRegression(C=0.5, class_weight='balanced', random_state=42)
    clf_event2.fit(X_train_scaled, y_event2_train)
    
    # 2. Probability of event |e| >= 3.0
    clf_event3 = LogisticRegression(C=0.5, class_weight='balanced', random_state=42)
    clf_event3.fit(X_train_scaled, y_event3_train)
    
    # 3. Event sign classifier
    # Fit sign on cases with meaningful residual (|e| >= 1.0)
    sign_submask = np.abs(y_res_train) >= 1.0
    y_sign_train = (np.sign(y_res_train[sign_submask]) > 0).astype(int)
    clf_sign = LogisticRegression(C=1.0, random_state=42)
    clf_sign.fit(X_train_scaled[sign_submask], y_sign_train)
    
    # 4. Expected magnitude conditional on large event
    reg_mag = Ridge(alpha=10.0, random_state=42)
    reg_mag.fit(X_train_scaled[sign_submask], np.abs(y_res_train[sign_submask]))
    
    # Predict for ALL rows
    X_all = df_master[tail_feature_cols].fillna(0.0).values
    X_all_scaled = scaler_tail.transform(X_all)
    
    p2 = clf_event2.predict_proba(X_all_scaled)[:, 1]
    p3 = clf_event3.predict_proba(X_all_scaled)[:, 1]
    p_pos_sign = clf_sign.predict_proba(X_all_scaled)[:, 1]
    pred_sign = np.where(p_pos_sign >= 0.5, 1.0, -1.0)
    pred_mag = np.maximum(1.5, reg_mag.predict(X_all_scaled))
    
    # Extreme event predicted correction (without artificial 0.1/0.15/0.25 caps)
    extreme_correction = p2 * pred_sign * pred_mag
    
    df_master['p_large_event_ge_2'] = p2
    df_master['p_large_event_ge_3'] = p3
    df_master['predicted_event_sign'] = pred_sign
    df_master['expected_magnitude_conditional'] = pred_mag
    df_master['extreme_event_correction'] = extreme_correction
    
    # Evaluate on Locked Dev Complexes
    auc_dev2 = roc_auc_score(df_master.loc[dev_eval_mask, 'event_ge_2'], p2[dev_eval_mask])
    brier_dev2 = brier_score_loss(df_master.loc[dev_eval_mask, 'event_ge_2'], p2[dev_eval_mask])
    
    print("\n  " + "="*60)
    print("  EVALUATION ON LOCKED DEVELOPMENT COMPLEXES (N=295):")
    print(f"    ROC-AUC (|e| >= 2.0):    {auc_dev2:.4f}")
    print(f"    Brier Score:             {brier_dev2:.4f}")
    print(f"    Mean Extreme Correction: {extreme_correction[dev_eval_mask].mean():.4f}")
    print(f"    Std Extreme Correction:  {extreme_correction[dev_eval_mask].std():.4f}")
    print(f"    Max Absolute Correction: {np.abs(extreme_correction[dev_eval_mask]).max():.4f}")
    print("  " + "="*60 + "\n")
    
    # Save output
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'y_baseline', 'y_target', 'residual_e',
        'event_ge_2', 'event_ge_3', 'p_large_event_ge_2', 'p_large_event_ge_3',
        'predicted_event_sign', 'expected_magnitude_conditional',
        'extreme_event_correction'
    ]
    df_out = df_master[out_cols]
    out_csv = "results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Extreme Event Predictions: {len(df_out)} rows -> {out_csv}")

if __name__ == "__main__":
    main()
