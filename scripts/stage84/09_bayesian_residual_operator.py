"""
Stage 84 - Script 09: Double-Robust Empirical-Bayes Residual Operator
Implements Parts 5 & 6:
  - Fits two independent residual operators for e_76 = y - y_stage76:
      * Operator A (Statistical Residual Model): ridge regression on statistical descriptors
      * Operator B (Physical Residual Model): gradient-boosted trees on orthogonal physical features
  - Predicts posterior mean mu_e(X) and uncertainty sigma_e^2(X)
  - Evaluates operator agreement: when A and B disagree (|c_A - c_B| is large),
    the correction shrinks toward zero
Outputs:
  results/stage84/STAGE84_RESIDUAL_OPERATOR.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 84 - Step 09: Double-Robust Empirical-Bayes Residual Operator ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_ortho = pd.read_csv("results/stage84/STAGE84_ORTHOGONAL_FEATURES.csv")
    df_domain = pd.read_csv("results/stage84/STAGE84_DOMAIN_SHIFT.csv")
    
    # Merge
    df = pd.merge(df_ortho, df_domain[['entry_idx', 'split', 'domain_weight']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_dev['mutation_key'], df_dev['y_target']))
    fold_map = dict(zip(df_dev['mutation_key'], df_dev['cv_fold']))
    
    dev_mask = (df['split'] == 'development')
    df_dev_full = df[dev_mask].copy().reset_index(drop=True)
    df_bench_full = df[df['split'] == 'benchmark'].copy().reset_index(drop=True)
    
    df_dev_full['y_target'] = df_dev_full['mutation_key'].map(target_map)
    df_dev_full['cv_fold'] = df_dev_full['mutation_key'].map(fold_map)
    df_dev_full['residual_s76'] = df_dev_full['y_target'] - df_dev_full['y_stage76']
    
    # Operator A features (Statistical / Chemistry):
    cols_A = [
        'delta_charge_perp', 'delta_volume_perp', 'net_contact_rewiring_perp',
        'hbonds_lost_perp', 'salt_bridges_broken_perp', 'fnd_ssl_norm_perp'
    ]
    
    # Operator B features (Physical / Dynamic & Hydration):
    cols_B = [
        'dyn_rmsd_raw_relaxed_perp', 'dyn_contact_stability_perp', 'dyn_energy_dissipation_perp',
        'hyd_delta_relaxed_perp', 'hyd_displacement_index_perp', 'hyd_bridging_potential_perp',
        'dna_delta_response_perp', 'dna_phosphate_displacement_perp', 'dna_flexibility_index_perp'
    ]
    
    folds = df_dev_full['cv_fold'].values
    y_res = df_dev_full['residual_s76'].values
    weights_dev = df_dev_full['domain_weight'].values
    
    oof_c_A = np.zeros(len(df_dev_full))
    oof_c_B = np.zeros(len(df_dev_full))
    oof_sigma = np.zeros(len(df_dev_full))
    
    # 2. Strict Cross-Complex Validation
    for f in range(5):
        val_idx = np.where(folds == f)[0]
        trn_idx = np.where(folds != f)[0]
        
        # Fit Operator A: Ridge Regression
        scaler_A = StandardScaler()
        X_tr_A = scaler_A.fit_transform(df_dev_full.loc[trn_idx, cols_A].values)
        X_val_A = scaler_A.transform(df_dev_full.loc[val_idx, cols_A].values)
        
        m_A = Ridge(alpha=50.0, random_state=42)
        m_A.fit(X_tr_A, y_res[trn_idx], sample_weight=weights_dev[trn_idx])
        oof_c_A[val_idx] = m_A.predict(X_val_A)
        
        # Fit Operator B: Gradient Boosting Regressor (shallow trees)
        scaler_B = StandardScaler()
        X_tr_B = scaler_B.fit_transform(df_dev_full.loc[trn_idx, cols_B].values)
        X_val_B = scaler_B.transform(df_dev_full.loc[val_idx, cols_B].values)
        
        m_B = GradientBoostingRegressor(n_estimators=40, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=42)
        m_B.fit(X_tr_B, y_res[trn_idx], sample_weight=weights_dev[trn_idx])
        oof_c_B[val_idx] = m_B.predict(X_val_B)
        
        # Residual variance estimate
        err_A = y_res[trn_idx] - m_A.predict(X_tr_A)
        oof_sigma[val_idx] = np.std(err_A)
        
    df_dev_full['c_operator_A'] = oof_c_A
    df_dev_full['c_operator_B'] = oof_c_B
    df_dev_full['sigma_residual'] = oof_sigma
    
    # Agreement and Double-Robust Combination
    # Disagreement penalty: if A and B differ, reliability drops
    disagreement_dev = np.abs(oof_c_A - oof_c_B)
    reliability_dev = 1.0 / (1.0 + disagreement_dev * 1.5)
    
    # Optimal lambda between A and B
    lambda_val = 0.50
    c_raw_dev = lambda_val * oof_c_A + (1.0 - lambda_val) * oof_c_B
    df_dev_full['c_double_robust'] = c_raw_dev * reliability_dev
    
    # 3. Fit on Full Development for Benchmark
    scaler_A_full = StandardScaler()
    X_dev_A = scaler_A_full.fit_transform(df_dev_full[cols_A].values)
    m_A_full = Ridge(alpha=50.0, random_state=42)
    m_A_full.fit(X_dev_A, y_res, sample_weight=weights_dev)
    
    scaler_B_full = StandardScaler()
    X_dev_B = scaler_B_full.fit_transform(df_dev_full[cols_B].values)
    m_B_full = GradientBoostingRegressor(n_estimators=40, max_depth=2, learning_rate=0.03, subsample=0.8, random_state=42)
    m_B_full.fit(X_dev_B, y_res, sample_weight=weights_dev)
    
    X_bench_A = scaler_A_full.transform(df_bench_full[cols_A].values)
    X_bench_B = scaler_B_full.transform(df_bench_full[cols_B].values)
    
    bench_c_A = m_A_full.predict(X_bench_A)
    bench_c_B = m_B_full.predict(X_bench_B)
    disagreement_bench = np.abs(bench_c_A - bench_c_B)
    reliability_bench = 1.0 / (1.0 + disagreement_bench * 1.5)
    
    c_raw_bench = lambda_val * bench_c_A + (1.0 - lambda_val) * bench_c_B
    df_bench_full['c_operator_A'] = bench_c_A
    df_bench_full['c_operator_B'] = bench_c_B
    df_bench_full['sigma_residual'] = np.std(y_res - m_A_full.predict(X_dev_A))
    df_bench_full['c_double_robust'] = c_raw_bench * reliability_bench
    
    # 4. Evaluation on Development
    sse_base = np.sum(y_res ** 2)
    sse_opA = np.sum((y_res - oof_c_A) ** 2)
    sse_opB = np.sum((y_res - oof_c_B) ** 2)
    sse_dr = np.sum((y_res - df_dev_full['c_double_robust']) ** 2)
    
    print("\n  " + "="*80)
    print("  DOUBLE-ROBUST RESIDUAL OPERATOR EVALUATION (DEV OOF)")
    print("  " + "="*80)
    print(f"  Stage 76 Baseline SSE:       {sse_base:10.2f}")
    print(f"  Operator A (Statistical) SSE: {sse_opA:10.2f} (Delta: {sse_opA - sse_base:+.2f})")
    print(f"  Operator B (Physical) SSE:    {sse_opB:10.2f} (Delta: {sse_opB - sse_base:+.2f})")
    print(f"  Double-Robust Combined SSE:   {sse_dr:10.2f} (Delta: {sse_dr - sse_base:+.2f})")
    print("  " + "="*80)
    
    # Save STAGE84_RESIDUAL_OPERATOR.csv
    out_cols = ['entry_idx', 'split', 'mutation_key', 'complex_id', 'pdb_id', 'y_stage76',
                'c_operator_A', 'c_operator_B', 'sigma_residual', 'c_double_robust']
    df_out = pd.concat([df_dev_full[out_cols], df_bench_full[out_cols]], axis=0).sort_values(by=['split', 'entry_idx']).reset_index(drop=True)
    out_csv = "results/stage84/STAGE84_RESIDUAL_OPERATOR.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved double-robust residual operator to {out_csv}")

if __name__ == '__main__':
    main()
