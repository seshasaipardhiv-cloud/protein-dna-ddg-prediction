"""
Stage 84 - Script 10: Target-Domain Complex Context & Multi-Scale Residual Model
Implements Parts 17, 18, 21:
  - Constructs multi-scale structural context vectors for each complex:
      C_target = [mean_relaxation, mean_dna_disp, mean_contact_density, mean_novelty, archetype_entropy]
  - Formulates multi-scale residual decomposition:
      c = c_local + c_complex + c_global
    where:
      * c_local: mutation-specific physical residual operator
      * c_complex: complex-level structural context adjustment
      * c_global: domain-level calibration regularized toward zero
Outputs:
  results/stage84/STAGE84_COMPLEX_CONTEXT.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 84 - Step 10: Target-Domain Complex Context & Multi-Scale Model ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMIC_TARGET_FEATURES.csv")
    df_dna = pd.read_csv("results/stage84/STAGE84_DNA_TARGET_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage84/STAGE84_HYDRATION_TARGET_FEATURES.csv")
    df_arch = pd.read_csv("results/stage83/STAGE83_ARCHETYPE_TRANSFER.csv")
    df_nov = pd.read_csv("results/stage83/STAGE83_NOVELTY_MODEL.csv")
    df_res = pd.read_csv("results/stage84/STAGE84_RESIDUAL_OPERATOR.csv")
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    
    # Merge master context features
    df = pd.merge(df_dyn[['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'dyn_rmsd_raw_relaxed', 'dyn_contact_occupancy_wt']], 
                  df_dna[['entry_idx', 'split', 'dna_delta_response', 'dna_phosphate_displacement']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_hyd[['entry_idx', 'split', 'hyd_delta_relaxed']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_arch[['entry_idx', 'split', 'archetype_entropy']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_nov[['entry_idx', 'split', 'structural_novelty_score', 'novelty_dampening_factor']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_res[['entry_idx', 'split', 'c_double_robust']], on=['entry_idx', 'split'])
    
    # Compute complex-level context features without labels
    ctx_cols = ['dyn_rmsd_raw_relaxed', 'dyn_contact_occupancy_wt', 'dna_delta_response', 
                'dna_phosphate_displacement', 'hyd_delta_relaxed', 'structural_novelty_score']
                
    cmpx_means = df.groupby('complex_id')[ctx_cols].transform('mean')
    cmpx_stds = df.groupby('complex_id')[ctx_cols].transform('std').fillna(0.0)
    
    for c in ctx_cols:
        df[f'cmpx_mean_{c}'] = cmpx_means[c]
        df[f'cmpx_std_{c}'] = cmpx_stds[c]
        
    cmpx_feature_cols = [f'cmpx_mean_{c}' for c in ctx_cols] + [f'cmpx_std_{c}' for c in ctx_cols] + ['archetype_entropy', 'novelty_dampening_factor']
    
    # Target and folds for dev
    target_map = dict(zip(df_dev['mutation_key'], df_dev['y_target']))
    fold_map = dict(zip(df_dev['mutation_key'], df_dev['cv_fold']))
    
    dev_mask = (df['split'] == 'development')
    df_dev_c = df[dev_mask].copy().reset_index(drop=True)
    df_bench_c = df[df['split'] == 'benchmark'].copy().reset_index(drop=True)
    
    df_dev_c['y_target'] = df_dev_c['mutation_key'].map(target_map)
    df_dev_c['cv_fold'] = df_dev_c['mutation_key'].map(fold_map)
    
    # Residual after local operator: e_local_rem = e_76 - c_local
    e_76_dev = df_dev_c['y_target'] - df_res[dev_mask]['y_stage76'].values
    e_rem = e_76_dev - df_dev_c['c_double_robust'].values
    folds = df_dev_c['cv_fold'].values
    
    # 2. Fit Complex Context Residual Operator c_complex inside training folds
    oof_c_complex = np.zeros(len(df_dev_c))
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        trn_idx = np.where(folds != f)[0]
        
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(df_dev_c.loc[trn_idx, cmpx_feature_cols].values)
        X_val = scaler.transform(df_dev_c.loc[val_idx, cmpx_feature_cols].values)
        
        m_ctx = Ridge(alpha=100.0, random_state=42)
        m_ctx.fit(X_tr, e_rem[trn_idx])
        oof_c_complex[val_idx] = m_ctx.predict(X_val)
        
    df_dev_c['c_complex'] = oof_c_complex
    
    # Fit full model on dev for benchmark
    scaler_full = StandardScaler()
    X_dev_all = scaler_full.fit_transform(df_dev_c[cmpx_feature_cols].values)
    m_ctx_full = Ridge(alpha=100.0, random_state=42)
    m_ctx_full.fit(X_dev_all, e_rem)
    
    X_bench_all = scaler_full.transform(df_bench_c[cmpx_feature_cols].values)
    df_bench_c['c_complex'] = m_ctx_full.predict(X_bench_all)
    
    # Global calibration offset (regularized toward zero, Part 21)
    # Mean residual across training universe shrunk by Bayesian prior
    global_offset = float(np.mean(e_rem) * 0.10)
    df_dev_c['c_global'] = global_offset
    df_bench_c['c_global'] = global_offset
    
    # Total Multi-Scale Residual Update:
    # c_multiscale = c_local + c_complex + c_global
    df_dev_c['c_multiscale_raw'] = df_dev_c['c_double_robust'] + df_dev_c['c_complex'] + df_dev_c['c_global']
    df_bench_c['c_multiscale_raw'] = df_bench_c['c_double_robust'] + df_bench_c['c_complex'] + df_bench_c['c_global']
    
    print("\n  " + "="*80)
    print("  MULTI-SCALE RESIDUAL MODEL SUMMARY")
    print("  " + "="*80)
    print(f"  Local Component (c_local) Mean / Std:     {df_dev_c['c_double_robust'].mean():.4f} / {df_dev_c['c_double_robust'].std():.4f}")
    print(f"  Complex Component (c_complex) Mean / Std: {df_dev_c['c_complex'].mean():.4f} / {df_dev_c['c_complex'].std():.4f}")
    print(f"  Global Component (c_global) Value:        {global_offset:.4f}")
    print(f"  Multi-Scale Total Mean / Std:             {df_dev_c['c_multiscale_raw'].mean():.4f} / {df_dev_c['c_multiscale_raw'].std():.4f}")
    print("  " + "="*80)
    
    # Save STAGE84_COMPLEX_CONTEXT.csv
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id',
                'c_double_robust', 'c_complex', 'c_global', 'c_multiscale_raw']
    df_out = pd.concat([df_dev_c[out_cols], df_bench_c[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage84/STAGE84_COMPLEX_CONTEXT.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved multi-scale complex context model to {out_csv}")

if __name__ == '__main__':
    main()
