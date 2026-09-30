"""
Stage 68 - Script 22: Expert 2 - Bayesian Hierarchical Mutation Field
Loads and refines Expert 2 (Bayesian hierarchical field with empirical Bayes
random effects and target-free structural complex transfer).
Outputs:
  results/stage68/stage68_expert2_bayesian.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 22: Expert 2 - Bayesian Hierarchical Field ===")
    
    bayes = np.load("results/stage68/stage68_bayesian_hierarchical_field.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    pred_e2_oof = bayes['pred_bayes_oof']
    pred_e2_bm  = bayes['pred_bayes_bm']
    
    sse_e2 = float(np.sum((y_dev - pred_e2_oof)**2))
    r_e2 = float(np.corrcoef(y_dev, pred_e2_oof)[0, 1])
    print(f"  Expert 2 (Bayesian Field) LOCO SSE: {sse_e2:.2f} (r = {r_e2:.4f})")
    
    out_path = "results/stage68/stage68_expert2_bayesian.npz"
    np.savez_compressed(
        out_path,
        pred_e2_oof=pred_e2_oof.astype(np.float32),
        pred_e2_bm=pred_e2_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
