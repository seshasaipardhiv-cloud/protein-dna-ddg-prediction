"""
Stage 70 - Script 41: Predictable Error Specialization
Trains a meta-classifier detecting when Stage 66 is systematically weak,
and trains a specialized invariant expert specifically for the high-error regime.
Outputs:
  results/stage70/stage70_specialist_weak_regime.npz
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV, LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 70 - Step 41: Predictable Error Specialization ===")
    
    df_oof = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    pre    = np.load("results/stage70/stage70_pretrained_foundation.npz")
    
    y_true = df_oof['y_true'].values
    y_s66  = df_oof['pred_s66'].values
    groups = df_oof['complex_id'].values
    
    X_dev = pre['Z_dev']
    X_bm  = pre['Z_bm']
    
    # 1. Identify Stage 66 weak regime (top 35% largest residual errors)
    res_s66 = (y_true - y_s66)**2
    weak_threshold = float(np.percentile(res_s66, 65))
    is_weak = (res_s66 >= weak_threshold).astype(int)
    
    scaler_dev = StandardScaler()
    X_dev_s = scaler_dev.fit_transform(X_dev)
    scaler_bm = StandardScaler()
    X_bm_s  = scaler_bm.fit_transform(X_bm)
    
    # Train meta-classifier predicting probability of Stage 66 weakness P(weak | x)
    clf = LogisticRegressionCV(cv=5, max_iter=500).fit(X_dev_s, is_weak)
    p_weak_dev = clf.predict_proba(X_dev_s)[:, 1]
    p_weak_bm  = clf.predict_proba(X_bm_s)[:, 1]
    
    # 2. Train specialist specifically weighted by p_weak
    gkf = GroupKFold(n_splits=5)
    pred_spec_oof = np.zeros_like(y_true)
    
    for tr, val in gkf.split(X_dev_s, y_true, groups=groups):
        # Sample weights favor weak regime
        sw = 1.0 + 3.0 * p_weak_dev[tr]
        reg = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_dev_s[tr], y_true[tr], sample_weight=sw)
        pred_spec_oof[val] = reg.predict(X_dev_s[val])
        
    sw_all = 1.0 + 3.0 * p_weak_dev
    final_spec = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit(X_dev_s, y_true, sample_weight=sw_all)
    pred_spec_bm = final_spec.predict(X_bm_s)
    
    # Evaluate performance on weak subset
    weak_mask = (is_weak == 1)
    sse_s66_weak = float(np.sum((y_true[weak_mask] - y_s66[weak_mask])**2))
    sse_spec_weak = float(np.sum((y_true[weak_mask] - pred_spec_oof[weak_mask])**2))
    
    print(f"  Weak Regime Specialization:")
    print(f"    Weak subset size: {np.sum(weak_mask)} mutations ({np.mean(weak_mask)*100:.1f}%)")
    print(f"    Stage 66 Weak SSE: {sse_s66_weak:.2f} | Specialist Weak SSE: {sse_spec_weak:.2f}")
    
    out_file = "results/stage70/stage70_specialist_weak_regime.npz"
    np.savez_compressed(
        out_file,
        p_weak_dev=p_weak_dev.astype(np.float32),
        p_weak_bm=p_weak_bm.astype(np.float32),
        pred_spec_oof=pred_spec_oof.astype(np.float32),
        pred_spec_bm=pred_spec_bm.astype(np.float32)
    )
    print(f"  Saved to {out_file}")

if __name__ == "__main__":
    main()
