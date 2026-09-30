"""
Stage 69 - Script 26: Expert 4 - Unlabeled Target-Adapted Expert
Trains a predictor directly on CORAL covariance-aligned representations X_dev_adapted:
  - Aligns development features toward the unlabeled benchmark distribution
  - Predicts benchmark using the adapted invariant causal manifold
Outputs:
  results/stage69/stage69_expert4_adapted.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold

def main():
    print("=== Stage 69 - Step 26: Expert 4 - Target-Adapted Invariant Expert ===")
    
    adapt = np.load("results/stage69/stage69_target_adaptation.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values.astype(np.float32)
    groups = df_dev['complex_id'].values
    
    X_dev_adapt = adapt['X_dev_adapted']
    X_bm        = adapt['X_bm']
    
    gkf = GroupKFold(n_splits=5)
    pred_adapt_oof = np.zeros_like(y_dev)
    
    for train_idx, val_idx in gkf.split(X_dev_adapt, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-2, 4, 30))
        reg.fit(X_dev_adapt[train_idx], y_dev[train_idx])
        pred_adapt_oof[val_idx] = reg.predict(X_dev_adapt[val_idx])
        
    final_reg = RidgeCV(alphas=np.logspace(-2, 4, 30)).fit(X_dev_adapt, y_dev)
    pred_adapt_bm = final_reg.predict(X_bm)
    
    sse_adapt = float(np.sum((y_dev - pred_adapt_oof)**2))
    r_adapt = float(np.corrcoef(y_dev, pred_adapt_oof)[0, 1])
    print(f"  Expert 4 (Adapted) LOCO SSE: {sse_adapt:.2f} (r = {r_adapt:.4f})")
    
    out_path = "results/stage69/stage69_expert4_adapted.npz"
    np.savez_compressed(
        out_path,
        pred_e4_oof=pred_adapt_oof.astype(np.float32),
        pred_e4_bm=pred_adapt_bm.astype(np.float32)
    )
    print(f"  Saved to {out_path}")

if __name__ == "__main__":
    main()
