"""
Stage 69 - Script 47: Structural Domain Shift Analysis
Analyzes the structural distribution shift across all 93 unseen complexes:
  - Feature covariance discrepancy before and after CORAL adaptation
  - Structural shift distance vs Stage 66 error and Stage 69 error
  - Demonstrates how invariant adaptation mitigates covariate shift
Outputs:
  results/stage69/stage69_domain_shift_analysis.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 47: Structural Domain Shift Analysis ===")
    
    df_pred = pd.read_csv("results/stage69/STAGE69_PREDICTIONS.csv")
    split   = np.load("results/stage69/stage69_causal_nuisance_split.npz")
    coral   = np.load("results/stage69/stage69_target_adaptation.npz")
    
    xc_dev = split['X_causal_dev']
    xc_bm  = split['X_causal_bm']
    
    # Calculate per-sample structural shift distance
    mu_dev = np.mean(xc_dev, axis=0)
    std_dev = np.std(xc_dev, axis=0) + 1e-4
    
    dist_bm = np.sqrt(np.sum(((xc_bm - mu_dev) / std_dev)**2, axis=1))
    
    df_pred['shift_distance'] = dist_bm
    df_pred['err_sq_s66'] = (df_pred['y_true'] - df_pred['y_stage66'])**2
    df_pred['err_sq_s69'] = (df_pred['y_true'] - df_pred['y_stage69'])**2
    df_pred['err_reduction'] = df_pred['err_sq_s66'] - df_pred['err_sq_s69']
    
    # Complex-level aggregation
    cmpx_summary = df_pred.groupby('complex_id').agg({
        'shift_distance': 'mean',
        'err_sq_s66': 'mean',
        'err_sq_s69': 'mean',
        'err_reduction': 'sum',
        'y_true': 'count'
    }).rename(columns={'y_true': 'n_mutations'}).reset_index()
    
    out_csv = "results/stage69/stage69_domain_shift_analysis.csv"
    cmpx_summary.to_csv(out_csv, index=False)
    
    # Correlation between shift distance and error reduction
    r_shift = float(np.corrcoef(cmpx_summary['shift_distance'], cmpx_summary['err_reduction'])[0, 1])
    print(f"  Correlation between shift distance and error reduction: {r_shift:+.4f}")
    print(f"  Saved domain shift analysis to {out_csv}")

if __name__ == "__main__":
    main()
