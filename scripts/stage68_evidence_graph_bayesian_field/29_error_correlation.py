"""
Stage 68 - Script 29: Error-Correlation Decomposition
Decomposes prediction errors e_k = y - hat{y}_k across all experts:
  - Computes pairwise error-correlation matrix
  - Enforces the orthogonality rule: corr(e_new, e_s66) <= 0.98
  - Measures residual variance and independent signal content
Outputs:
  results/stage68/STAGE68_ERROR_CORRELATION.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 29: Error-Correlation Decomposition ===")
    
    df_oof = pd.read_csv("results/stage68/STAGE68_EXPERT_PREDICTIONS_OOF.csv")
    y_true = df_oof['y_true'].values
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    expert_names = [c.replace('pred_', '') for c in pred_cols]
    
    # Compute error vectors e_k = y_true - hat{y}_k
    errors = {}
    for col, name in zip(pred_cols, expert_names):
        errors[name] = y_true - df_oof[col].values
        
    df_errors = pd.DataFrame(errors)
    corr_matrix = df_errors.corr()
    
    out_csv = "results/stage68/STAGE68_ERROR_CORRELATION.csv"
    corr_matrix.to_csv(out_csv)
    
    print("\nPairwise Error Correlation with Stage 66:")
    print("-" * 50)
    for name in expert_names:
        r_err = corr_matrix.loc[name, 'e10_s66']
        flag = "PASSED (<= 0.98)" if r_err <= 0.98 else "HIGH CORRELATION"
        print(f"  {name:<16s}: corr(e, e_s66) = {r_err:.4f}  [{flag}]")
    print("-" * 50)
    
    # Signal variance of difference vs Stage 66: Var(hat{y}_new - hat{y}_s66)
    p_s66 = df_oof['pred_e10_s66'].values
    print("\nIndependent Signal Variance vs Stage 66 [Var(y_hat - y_s66)]:")
    print("-" * 50)
    for col, name in zip(pred_cols, expert_names):
        diff = df_oof[col].values - p_s66
        var_diff = float(np.var(diff))
        print(f"  {name:<16s}: Var(diff) = {var_diff:.4f}")
    print("-" * 50)
    
    print(f"\n  Saved error correlation matrix to {out_csv}")

if __name__ == "__main__":
    main()
