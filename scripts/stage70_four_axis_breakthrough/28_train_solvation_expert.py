"""
Stage 70 - Script 28: Solvation & Hydrophobic Effect Specialist Expert
Specialized in desolvation penalties, hydrophobic burial, and solvent-accessible surface area.
Outputs:
  results/stage70/stage70_expert_solvation.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 28: Solvation Specialist Expert ===")
    
    mv = np.load("results/stage69/stage69_multiview_representations.npz")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    
    y_dev = df_dev['y_true'].values
    groups = df_dev['complex_id'].values
    
    # Solvation channels: View 3 (32 dims)
    X_dev = mv['V_dev'][:, 96:128]
    X_bm  = mv['V_bm'][:, 96:128]
    
    scaler_dev = StandardScaler()
    X_dev_s = scaler_dev.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    gkf = GroupKFold(n_splits=5)
    pred_oof = np.zeros_like(y_dev)
    
    for tr, val in gkf.split(X_dev_s, y_dev, groups=groups):
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_dev_s[tr], y_dev[tr])
        pred_oof[val] = reg.predict(X_dev_s[val])
        
    final_reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_dev_s, y_dev)
    pred_bm = final_reg.predict(X_bm_s)
    
    sse = float(np.sum((y_dev - pred_oof)**2))
    r   = float(np.corrcoef(y_dev, pred_oof)[0, 1])
    print(f"  Solvation Expert LOCO SSE: {sse:.2f} (r = {r:.4f})")
    
    out_file = "results/stage70/stage70_expert_solvation.npz"
    np.savez_compressed(
        out_file,
        pred_oof=pred_oof.astype(np.float32),
        pred_bm=pred_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
