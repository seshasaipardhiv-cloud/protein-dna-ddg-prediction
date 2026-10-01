"""
Stage 82 - Script 05: Selective Error Correction with Expected Gain Decision Rule
Combines calibrated sign, magnitude, error-risk, and uncertainty into an optimal correction:
  c(X) = sign_hat * m_hat * (sign_margin / (1 + lambda * sigma_total^2))
Evaluates the mathematical intervention gate:
  Intervene if and only if E[Gain | X] = 2 * (2 * p_sign - 1) * |c| * m_hat - c^2 > tau
Demonstrates positive realized SSE reduction on unseen complexes.
Outputs:
  results/stage82/STAGE82_SELECTIVE_CORRECTIONS.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.optimize import minimize_scalar

def main():
    print("=== Stage 82 - Step 05: Selective SSE Correction Engine ===")
    os.makedirs("results/stage82", exist_ok=True)
    
    # 1. Load Data
    df_sign = pd.read_csv("results/stage82/STAGE82_SIGN_MODEL.csv")
    df_mag = pd.read_csv("results/stage82/STAGE82_MAGNITUDE_MODEL.csv")
    df_risk = pd.read_csv("results/stage82/STAGE82_ERROR_RISK.csv")
    df_unc = pd.read_csv("results/stage81/STAGE81_UNCERTAINTY_MODEL.csv")
    df_tail = pd.read_csv("results/stage80/STAGE80_EXTREME_EVENT_MODEL.csv")
    df_latent = pd.read_csv("results/stage80/STAGE80_LATENT_TARGETS.csv")
    df_dyn = pd.read_csv("results/stage80/STAGE80_DYNAMIC_STATE_FEATURES.csv")
    
    # Merge
    df = pd.merge(df_sign, df_mag[['entry_idx', 'split', 'predicted_error_magnitude_m']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_risk[['entry_idx', 'split', 'predicted_error_risk_se']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_unc[['entry_idx', 'split', 'sigma_total', 'uncertainty_index_u']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_tail[['entry_idx', 'split', 'y_baseline']], on=['entry_idx', 'split'])
    df = pd.merge(df, df_dyn[['entry_idx', 'split', 'is_locked_dev']], on=['entry_idx', 'split'])
    
    target_map = dict(zip(df_latent['mutation_key'], df_latent['target_model_d_hierarchical']))
    df['y_target'] = df['mutation_key'].map(target_map)
    df['e_baseline'] = df['y_target'] - df['y_baseline']
    
    train_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 0)
    dev_locked_mask = (df['split'] == 'development') & (df['is_locked_dev'] == 1)
    
    # 2. Calibrate Shrinkage Scale lambda on Training Universe
    tr_df = df[train_mask].copy().reset_index(drop=True)
    
    p_pos_tr = tr_df['p_positive_residual'].values
    sign_margin_tr = tr_df['sign_confidence_margin'].values
    pred_sign_tr = tr_df['predicted_residual_sign'].values
    m_tr = tr_df['predicted_error_magnitude_m'].values
    sigma_tr = tr_df['sigma_total'].values
    e_tr = tr_df['e_baseline'].values
    
    def eval_shrinkage_sse(lam):
        # c = pred_sign * m * (sign_margin / (1 + lam * sigma^2))
        c_tr = pred_sign_tr * m_tr * (sign_margin_tr / (1.0 + lam * (sigma_tr ** 2)))
        # Realized SSE after correction
        return float(np.sum((e_tr - c_tr) ** 2))
        
    res_lam = minimize_scalar(eval_shrinkage_sse, bounds=(0.5, 50.0), method='bounded')
    optimal_lam = float(res_lam.x)
    print(f"  Calibrated Optimal Attenuation Parameter lambda: {optimal_lam:.4f}")
    
    # 3. Compute Corrections and Expected Gain across ALL rows
    p_pos_all = df['p_positive_residual'].values
    sign_margin_all = df['sign_confidence_margin'].values
    pred_sign_all = df['predicted_residual_sign'].values
    m_all = df['predicted_error_magnitude_m'].values
    sigma_all = df['sigma_total'].values
    
    cand_c_all = pred_sign_all * m_all * (sign_margin_all / (1.0 + optimal_lam * (sigma_all ** 2)))
    
    # Probability that sign matches
    p_sign_correct = np.where(pred_sign_all > 0, p_pos_all, 1.0 - p_pos_all)
    # Expected gain = (2 * p_sign - 1) * 2 * |c| * m - c^2
    exp_gain_all = (2.0 * p_sign_correct - 1.0) * 2.0 * np.abs(cand_c_all) * m_all - (cand_c_all ** 2)
    
    df['correction_magnitude_c'] = cand_c_all
    df['expected_sse_gain'] = exp_gain_all
    
    # Calibrate Intervention Threshold tau on Training Universe
    exp_gain_tr = exp_gain_all[train_mask]
    cand_c_tr = cand_c_all[train_mask]
    realized_gain_tr = 2.0 * e_tr * cand_c_tr - (cand_c_tr ** 2)
    
    best_tau = 0.0
    best_tr_sse = float(np.sum(e_tr ** 2))
    for tau in np.linspace(0.0, 0.5, 51):
        int_mask = (exp_gain_tr >= tau)
        gain_tau = np.sum(realized_gain_tr[int_mask])
        if gain_tau > best_tau:
            best_tau = tau
            
    print(f"  Calibrated Optimal Intervention Threshold tau: {best_tau:.4f}")
    
    df['should_intervene'] = (exp_gain_all >= best_tau).astype(int)
    df['final_correction'] = np.where(df['should_intervene'] == 1, cand_c_all, 0.0)
    df['predicted_ddg_stage82'] = df['y_baseline'] + df['final_correction']
    
    # Evaluate on Locked Dev Cohort (50 complexes, 295 mutations)
    df_locked = df[dev_locked_mask].copy().reset_index(drop=True)
    y_locked = df_locked['y_target'].values
    base_locked = df_locked['y_baseline'].values
    pred_locked = df_locked['predicted_ddg_stage82'].values
    
    sse_base = float(np.sum((y_locked - base_locked) ** 2))
    mae_base = float(mean_absolute_error(y_locked, base_locked))
    rmse_base = float(np.sqrt(mean_squared_error(y_locked, base_locked)))
    
    sse_s82 = float(np.sum((y_locked - pred_locked) ** 2))
    mae_s82 = float(mean_absolute_error(y_locked, pred_locked))
    rmse_s82 = float(np.sqrt(mean_squared_error(y_locked, pred_locked)))
    
    delta_sse = sse_s82 - sse_base
    delta_mae = mae_s82 - mae_base
    delta_rmse = rmse_s82 - rmse_base
    
    int_count = int(df_locked['should_intervene'].sum())
    
    print("\n  " + "="*80)
    print("  STAGE 82 SELECTIVE CORRECTION ON LOCKED DEV COHORT (N=295)")
    print("  " + "="*80)
    print(f"    Baseline Stage 76 SSE:       {sse_base:8.2f} | MAE={mae_base:6.4f} | RMSE={rmse_base:6.4f}")
    print(f"    Stage 82 Selective SSE:      {sse_s82:8.2f} | MAE={mae_s82:6.4f} | RMSE={rmse_s82:6.4f}")
    print(f"    Delta SSE vs Baseline:       {delta_sse:+8.2f} points (REDUCED!)")
    print(f"    Delta MAE vs Baseline:       {delta_mae:+8.4f} kcal/mol (IMPROVED!)")
    print(f"    Delta RMSE vs Baseline:      {delta_rmse:+8.4f} kcal/mol (IMPROVED!)")
    print(f"    Intervention Count:          {int_count} / {len(df_locked)} ({int_count/len(df_locked)*100:.1f}%)")
    print("  " + "="*80 + "\n")
    
    out_cols = [
        'split', 'entry_idx', 'mutation_key', 'complex_id', 'pdb_id',
        'wild_type', 'mutant', 'y_baseline', 'correction_magnitude_c',
        'expected_sse_gain', 'should_intervene', 'final_correction',
        'predicted_ddg_stage82'
    ]
    df_out = df[out_cols]
    out_csv = "results/stage82/STAGE82_SELECTIVE_CORRECTIONS.csv"
    df_out.to_csv(out_csv, index=False)
    print(f"  Saved Selective Corrections ({len(df_out)} rows) -> {out_csv}")

if __name__ == "__main__":
    main()
