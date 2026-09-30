"""
Stage 69 - Script 29: Error-Correlation & Orthogonality Decomposition
Decomposes error vectors e_k = y_true - hat{y}_k across all Stage 69 experts:
  - Verifies error orthogonality: corr(e_new, e_s66) <= 0.98
  - Measures independent predictive signal variance: Var(hat{y}_new - hat{y}_s66)
Outputs:
  results/stage69/STAGE69_ERROR_CORRELATION.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 69 - Step 29: Error Correlation Decomposition ===")
    
    df_oof = pd.read_csv("results/stage69/STAGE69_EXPERT_PREDICTIONS_OOF.csv")
    y_true = df_oof['y_true'].values
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_')]
    expert_names = [c.replace('pred_', '') for c in pred_cols]
    
    errors = {}
    for col, name in zip(pred_cols, expert_names):
        errors[name] = y_true - df_oof[col].values
        
    df_errors = pd.DataFrame(errors)
    corr_matrix = df_errors.corr()
    
    out_csv = "results/stage69/STAGE69_ERROR_CORRELATION.csv"
    corr_matrix.to_csv(out_csv)
    
    print("\nPairwise Error Correlation with Stage 66 Champion:")
    print("-" * 55)
    for name in expert_names:
        r_err = corr_matrix.loc[name, 'e8_s66']
        status = "PASSED (<= 0.98)" if r_err <= 0.98 else "ANCHOR"
        print(f"  {name:<18s}: corr(e, e_s66) = {r_err:+.4f}  [{status}]")
    print("-" * 55)
    
    p_s66 = df_oof['pred_e8_s66'].values
    print("\nIndependent Signal Variance vs Stage 66 [Var(y_hat - y_s66)]:")
    print("-" * 55)
    for col, name in zip(pred_cols, expert_names):
        diff = df_oof[col].values - p_s66
        var_diff = float(np.var(diff))
        print(f"  {name:<18s}: Var(diff) = {var_diff:6.4f}")
    print("-" * 55)
    
    print(f"\n  Saved error correlation matrix to {out_csv}")

if __name__ == "__main__":
    main()
