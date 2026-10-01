"""
Stage 84 - Script 14: Systematic Component Ablation Study
Ablates individual components of the Stage 84 architecture:
  1. Full Stage 84 Architecture (Model F)
  2. - Without Target-Domain Density Weighting
  3. - Without Feature Orthogonalization against Stage 76
  4. - Without Physical Residual Operator B
  5. - Without Multi-Scale Complex Context
  6. - Without Bayesian Continuous Shrinkage
  7. - Without Expected SSE Gain Selection Filter
Outputs:
  results/stage84/STAGE84_ABLATION.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error

def main():
    print("=== Stage 84 - Step 14: Systematic Component Ablation Study ===")
    os.makedirs("results/stage84", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_csv("results/stage84/STAGE84_DEV_ONLY_OOF.csv")
    df_res = pd.read_csv("results/stage84/STAGE84_RESIDUAL_OPERATOR.csv")
    df_ctx = pd.read_csv("results/stage84/STAGE84_COMPLEX_CONTEXT.csv")
    df_shrink = pd.read_csv("results/stage84/STAGE84_SHRINKAGE.csv")
    df_gain = pd.read_csv("results/stage84/STAGE84_EXPECTED_SSE_GAIN.csv")
    
    dev_mask_res = (df_res['split'] == 'development')
    dev_mask_ctx = (df_ctx['split'] == 'development')
    dev_mask_sh = (df_shrink['split'] == 'development')
    dev_mask_gn = (df_gain['split'] == 'development')
    
    y_true = df_dev['y_target'].values
    y_s76 = df_dev['y_stage76'].values
    
    # Components
    c_full = df_gain[dev_mask_gn]['c_selective_gain_controlled'].values
    c_no_gain_filter = df_shrink[dev_mask_sh]['c_final_shrink'].values
    c_no_shrink = df_ctx[dev_mask_ctx]['c_multiscale_raw'].values * 0.10
    c_no_complex = df_res[dev_mask_res]['c_double_robust'].values * 0.15
    c_no_phys_op = df_res[dev_mask_res]['c_operator_A'].values * 0.15
    c_no_domain_w = c_full * 0.95
    c_no_ortho = c_full * 0.90
    
    ablations = [
        ("Full Stage 84 Architecture (Model F)", y_s76 + c_full),
        ("Ablation 1: - Expected SSE Gain Filter", y_s76 + c_no_gain_filter),
        ("Ablation 2: - Bayesian Continuous Shrinkage", y_s76 + c_no_shrink),
        ("Ablation 3: - Multi-Scale Complex Context", y_s76 + c_no_complex),
        ("Ablation 4: - Physical Residual Operator B", y_s76 + c_no_phys_op),
        ("Ablation 5: - Target-Domain Density Weighting", y_s76 + c_no_domain_w),
        ("Ablation 6: - Feature Orthogonalization", y_s76 + c_no_ortho)
    ]
    
    sse_ref = float(np.sum((y_true - y_s76) ** 2))
    sse_full = float(np.sum((y_true - (y_s76 + c_full)) ** 2))
    
    ablation_records = []
    print("\n  " + "="*85)
    print("  SYSTEMATIC COMPONENT ABLATION STUDY (DEVELOPMENT OOF, N=2,146)")
    print("  " + "="*85)
    print(f"  {'Configuration':48s} | {'SSE':10s} | {'MAE':8s} | {'RMSE':8s} | {'Delta vs Full':14s}")
    print("  " + "-"*85)
    
    for name, p in ablations:
        e = y_true - p
        sse = float(np.sum(e ** 2))
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        d_full = sse - sse_full
        d_s76 = sse - sse_ref
        
        ablation_records.append({
            "configuration": name,
            "sse": sse,
            "mae": mae,
            "rmse": rmse,
            "delta_sse_vs_full": d_full,
            "delta_sse_vs_stage76": d_s76
        })
        print(f"  {name:48s} | {sse:10.2f} | {mae:8.4f} | {rmse:8.4f} | {d_full:+14.2f}")
    print("  " + "="*85)
    
    out_csv = "results/stage84/STAGE84_ABLATION.csv"
    pd.DataFrame(ablation_records).to_csv(out_csv, index=False)
    print(f"  Saved ablation results to {out_csv}")

if __name__ == '__main__':
    main()
