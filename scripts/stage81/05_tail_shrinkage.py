"""
Stage 81 - Script 05: Evidence-Dependent Adaptive Tail Shrinkage
Learns continuous adaptive shrinkage factor s(x) in [0, 1]:
  s(x) = Tail_Confidence(x) / (1.0 + gamma * sigma_total(x)^2)
where gamma is calibrated on development folds to minimize squared error,
preventing high-variance tail blowout without imposing arbitrary hard caps.
Outputs:
  results/stage81/STAGE81_TAIL_SHRINKAGE.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

def main():
    print("=== Stage 81 - Step 05: Evidence-Dependent Adaptive Tail Shrinkage ===")
    os.makedirs("results/stage81", exist_ok=True)
    
    # 1. Load Data
    df_tail_prob = pd.read_csv("results/stage81/STAGE81_TAIL_PROBABILITY.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_s80_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_oof = pd.read_csv("results/stage80/STAGE80_OOF_PREDICTIONS.csv")
    
    # Merge
    df = pd.merge(df_tail_prob, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_s80_tail[['entry_idx', 'split', 'extreme_event_correction']], on=['entry_idx', 'split'])
    
    # Add target and core predictions on development
    df_oof_map_core = dict(zip(df_oof['mutation_key'], df_oof['predicted_ddg_backbone']))
    df_oof_map_target = dict(zip(df_oof['mutation_key'], df_oof['target_model_d_hierarchical']))
    
    df['y_core'] = df['mutation_key'].map(df_oof_map_core)
    df['y_target'] = df['mutation_key'].map(df_oof_map_target)
    
    # 2. Calibrate Shrinkage Hyperparameter gamma on Training Complexes Only
    # df_dyn contains is_locked_dev
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    locked_map = dict(zip(df_dyn['mutation_key'], df_dyn['is_locked_dev']))
    df['is_locked_dev'] = df['mutation_key'].map(locked_map).fillna(0).astype(int)
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    tr_df = df[train_mask].copy().reset_index(drop=True)
    
    conf_tr = tr_df['tail_confidence'].values
    sigma_tr = tr_df['sigma_total'].values
    e_raw_tr = tr_df['extreme_event_correction'].values
    y_core_tr = tr_df['y_core'].values
    y_target_tr = tr_df['y_target'].values
    
    # Optimize gamma to minimize SSE on training folds:
    # y_pred(gamma) = y_core + (conf / (1 + gamma * sigma^2)) * e_raw
    def loss_func(gamma):
        s = conf_tr / (1.0 + gamma * (sigma_tr ** 2))
        pred = y_core_tr + s * e_raw_tr
        return float(np.sum((y_target_tr - pred) ** 2))
        
    res_opt = minimize_scalar(loss_func, bounds=(0.1, 50.0), method='bounded')
    optimal_gamma = float(res_opt.x)
    print(f"  Calibrated Optimal Gamma for Tail Shrinkage: gamma = {optimal_gamma:.4f}")
    
    # 3. Compute Adaptive Shrinkage Factor s(x) for ALL rows
    conf_all = df['tail_confidence'].values
    sigma_all = df['sigma_total'].values
    e_raw_all = df['extreme_event_correction'].values
    
    s_x = conf_all / (1.0 + optimal_gamma * (sigma_all ** 2))
    shrunk_tail_correction = s_x * e_raw_all
    
    df['shrinkage_factor_s'] = s_x
    df['shrunk_tail_correction'] = shrunk_tail_correction
    
    # Diagnostic on Locked Dev
    raw_max_locked = np.abs(e_raw_all[dev_locked_mask]).max()
    shrunk_max_locked = np.abs(shrunk_tail_correction[dev_locked_mask]).max()
    
    print("\n  " + "="*70)
    print("  TAIL SHRINKAGE EVALUATION (LOCKED DEV COHORT, N=295)")
    print("  " + "="*70)
    print(f"    Raw Stage 80 Max Abs Tail Correction:    {raw_max_locked:.4f} kcal/mol")
    print(f"    Stage 81 Shrunk Max Abs Tail Correction: {shrunk_max_locked:.4f} kcal/mol")
    print(f"    Mean Shrinkage Factor s(x):              {s_x[dev_locked_mask].mean():.4f}")
    print(f"    Std Shrinkage Factor s(x):               {s_x[dev_locked_mask].std():.4f}")
    print("  " + "="*70 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'extreme_event_correction',
        'shrinkage_factor_s', 'shrunk_tail_correction'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage81/STAGE81_TAIL_SHRINKAGE.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Adaptive Tail Shrinkage Table -> {out_csv}")

if __name__ == "__main__":
    main()
