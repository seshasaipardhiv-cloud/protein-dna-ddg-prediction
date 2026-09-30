"""
Stage 70 - Script 39: Error Correlation & Orthogonal Signal Decomposition
Analyzes error diversity and residual independence vs Stage 66 champion:
  - Error correlation: corr(e_k, e_66) where e_k = y - y_hat_k
  - Signal diversity: Var(y_hat_k - y_hat_66)
Outputs:
  results/stage70/STAGE70_ERROR_CORRELATION.csv
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 70 - Step 39: Error Correlation Decomposition ===")
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    y_true = df_oof['y_true'].values
    y_s66  = df_oof['pred_s66'].values
    e_s66  = y_true - y_s66
    
    pred_cols = [c for c in df_oof.columns if c.startswith('pred_') and c != 'pred_s66']
    
    records = []
    for col in pred_cols:
        name = col.replace('pred_', '')
        y_k = df_oof[col].values
        e_k = y_true - y_k
        
        corr_err = float(np.corrcoef(e_k, e_s66)[0, 1]) if np.std(e_k) > 1e-6 else 1.0
        var_diff = float(np.var(y_k - y_s66))
        
        # Information diversity passes if error correlation <= 0.98 and variance > 0
        diverse = (corr_err <= 0.98) and (var_diff > 1e-4)
        records.append({
            'expert': name,
            'error_corr_vs_s66': corr_err,
            'var_pred_diff_vs_s66': var_diff,
            'independent_signal': diverse
        })
        
    df_corr = pd.DataFrame(records)
    out_csv = "results/stage70/STAGE70_ERROR_CORRELATION.csv"
    df_corr.to_csv(out_csv, index=False)
    
    print("\n" + "="*75)
    print(f"{'Expert':<20} | {'corr(e, e_s66)':<16} | {'Var(diff)':<12} | {'Independent':<12}")
    print("="*75)
    for r in records:
        print(f"{r['expert']:<20} | {r['error_corr_vs_s66']:16.4f} | {r['var_pred_diff_vs_s66']:12.4f} | {str(r['independent_signal']):<12}")
    print("="*75)
    print(f"  Saved {out_csv}")

if __name__ == "__main__":
    main()
