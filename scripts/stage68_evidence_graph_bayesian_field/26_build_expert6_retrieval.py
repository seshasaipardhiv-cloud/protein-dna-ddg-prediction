"""
Stage 68 - Script 26: Expert 6 - Structural Analogue Transfer
Evaluates case-based structural retrieval transfer under LOCO isolation.
Outputs:
  results/stage68/stage68_expert6_retrieval.npz
"""
import numpy as np
import pandas as pd

def main():
    print("=== Stage 68 - Step 26: Expert 6 - Structural Analogue Retrieval ===")
    
    ret = np.load("results/stage68/stage68_structural_retrieval.npz")
    df_dev = pd.read_parquet("results/stage68/stage68_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    pred_e6_oof = ret['pred_ret_oof']
    pred_e6_bm  = ret['pred_ret_bm']
    
    sse_e6 = float(np.sum((y_dev - pred_e6_oof)**2))
    r_e6 = float(np.corrcoef(y_dev, pred_e6_oof)[0, 1])
    print(f"  Expert 6 (Retrieval) LOCO SSE: {sse_e6:.2f} (r = {r_e6:.4f})")
    
    out_path = "results/stage68/stage68_expert6_retrieval.npz"
    np.savez_compressed(
        out_path,
        pred_e6_oof=pred_e6_oof.astype(np.float32),
        pred_e6_bm=pred_e6_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
