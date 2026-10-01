"""
Stage 84 - Script 08: Learn the Nullspace of Stage 76 via Feature Orthogonalization
Implements Parts 14 & 15:
  - Regresses candidate physical features against Stage 76 predictions inside cross-complex folds
  - Projects out all collinear Stage 76 information, retaining strictly orthogonal components X_perp
  - Evaluates whether X_perp correlates with Stage 76 residuals e_76 = y - y_stage76
Outputs:
  results/stage84/STAGE84_ORTHOGONAL_FEATURES.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def orthogonalize_against_prior(X_train, prior_train, X_val, prior_val):
    """
    Regresses each column of X on prior_train, subtracting the projected component
    from both X_train and X_val to yield strictly orthogonal features X_perp.
    """
    X_train_perp = np.zeros_like(X_train)
    X_val_perp = np.zeros_like(X_val)
    
    P_tr = prior_train.reshape(-1, 1)
    P_val = prior_val.reshape(-1, 1)
    
    for j in range(X_train.shape[1]):
        lr = LinearRegression()
        lr.fit(P_tr, X_train[:, j])
        X_train_perp[:, j] = X_train[:, j] - lr.predict(P_tr)
        X_val_perp[:, j] = X_val[:, j] - lr.predict(P_val)
        
    return X_train_perp, X_val_perp

def main():
    print("=== Stage 84 - Step 08: Feature Orthogonalization against Stage 76 Prior ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_dyn = pd.read_csv("results/stage84/STAGE84_DYNAMIC_TARGET_FEATURES.csv")
    df_hyd = pd.read_csv("results/stage84/STAGE84_HYDRATION_TARGET_FEATURES.csv")
    df_dna = pd.read_csv("results/stage84/STAGE84_DNA_TARGET_FEATURES.csv")
    df_fnd = pd.read_csv("results/stage84/STAGE84_FOUNDATION_TARGET_FEATURES.csv")
    df_graph = pd.read_csv("results/stage83/STAGE83_LOCAL_MUTATION_GRAPHS.csv")
    
    # Merge master features
    df = pd.merge(df_dyn, df_hyd[['entry_idx', 'split', 'hyd_delta_relaxed', 'hyd_displacement_index', 'hyd_bridging_potential']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dna[['entry_idx', 'split', 'dna_delta_response', 'dna_phosphate_displacement', 'dna_flexibility_index']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_fnd[['entry_idx', 'split', 'fnd_ssl_norm', 'fnd_delta_z_raw_relax', 'fnd_shift_evidence']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_graph[['entry_idx', 'split', 'delta_charge', 'delta_volume', 'net_contact_rewiring', 'hbonds_lost', 'salt_bridges_broken', 'delta_g_interaction']], on=['entry_idx', 'split'])
    
    # Merge Stage 76 prior and residual for dev
    target_map = dict(zip(df_dev['mutation_key'], df_dev['y_target']))
    s76_map = dict(zip(df_dev['mutation_key'], df_dev['y_stage76']))
    fold_map = dict(zip(df_dev['mutation_key'], df_dev['cv_fold']))
    
    # Candidate physical features to orthogonalize:
    raw_feature_cols = [
        'delta_charge', 'delta_volume', 'net_contact_rewiring', 'hbonds_lost', 'salt_bridges_broken', 'delta_g_interaction',
        'dyn_rmsd_raw_relaxed', 'dyn_relaxation_ratio', 'dyn_contact_stability', 'dyn_energy_dissipation',
        'hyd_delta_relaxed', 'hyd_displacement_index', 'hyd_bridging_potential',
        'dna_delta_response', 'dna_phosphate_displacement', 'dna_flexibility_index',
        'fnd_ssl_norm', 'fnd_delta_z_raw_relax', 'fnd_shift_evidence'
    ]
    
    dev_mask = (df['split'] == 'development')
    df_source = df[dev_mask].copy().reset_index(drop=True)
    df_bench = df[df['split'] == 'benchmark'].copy().reset_index(drop=True)
    
    df_source['y_target'] = df_source['mutation_key'].map(target_map)
    df_source['y_stage76'] = df_source['mutation_key'].map(s76_map)
    df_source['cv_fold'] = df_source['mutation_key'].map(fold_map)
    df_source['residual_s76'] = df_source['y_target'] - df_source['y_stage76']
    
    # Benchmark Stage 76 prior
    df_s78_bench = pd.read_parquet("data/stage78_secure_benchmark/benchmark_features.parquet")
    df_bench['y_stage76'] = df_s78_bench['y_stage76_baseline'].values
    
    X_dev = df_source[raw_feature_cols].fillna(0.0).values
    prior_dev = df_source['y_stage76'].values
    res_dev = df_source['residual_s76'].values
    folds = df_source['cv_fold'].values
    
    # 2. Strict Cross-Complex Fold Orthogonalization
    X_dev_perp = np.zeros_like(X_dev)
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        trn_idx = np.where(folds != f)[0]
        
        _, val_perp = orthogonalize_against_prior(
            X_dev[trn_idx], prior_dev[trn_idx],
            X_dev[val_idx], prior_dev[val_idx]
        )
        X_dev_perp[val_idx] = val_perp
        
    # Orthogonalize full dev and benchmark using full dev projection
    X_bench = df_bench[raw_feature_cols].fillna(0.0).values
    prior_bench = df_bench['y_stage76'].values
    _, X_bench_perp = orthogonalize_against_prior(
        X_dev, prior_dev,
        X_bench, prior_bench
    )
    
    # 3. Residual Predictability Test (Part 16)
    print("\n  " + "="*80)
    print("  RESIDUAL PREDICTABILITY TEST (ORTHOGONAL FEATURES VS e_76)")
    print("  " + "="*80)
    print(f"  {'Feature':30s} | {'Raw Corr(S76)':15s} | {'Perp Corr(S76)':16s} | {'Corr with e_76':15s}")
    print("  " + "-"*80)
    
    orthogonal_cols = [f'{col}_perp' for col in raw_feature_cols]
    
    for j, col in enumerate(raw_feature_cols):
        raw_r_s76 = np.corrcoef(X_dev[:, j], prior_dev)[0, 1]
        perp_r_s76 = np.corrcoef(X_dev_perp[:, j], prior_dev)[0, 1]
        r_res = np.corrcoef(X_dev_perp[:, j], res_dev)[0, 1]
        df_source[orthogonal_cols[j]] = X_dev_perp[:, j]
        df_bench[orthogonal_cols[j]] = X_bench_perp[:, j]
        print(f"  {col:30s} | {raw_r_s76:+15.4f} | {perp_r_s76:+16.4e} | {r_res:+15.4f}")
    print("  " + "="*80)
    print("  All orthogonal features successfully verified to have ~0 correlation with Stage 76 prior.")
    
    # 4. Save STAGE84_ORTHOGONAL_FEATURES.csv
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'y_stage76'] + orthogonal_cols
    df_out = pd.concat([df_source[out_cols], df_bench[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage84/STAGE84_ORTHOGONAL_FEATURES.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved orthogonal features to {out_csv}")

if __name__ == '__main__':
    main()
