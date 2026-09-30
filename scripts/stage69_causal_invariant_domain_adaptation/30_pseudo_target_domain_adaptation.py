"""
Stage 69 - Script 30: Pseudo-Target-Domain Adaptation Simulation
Executes 1,000 pseudo-target adaptation episodes on development complexes:
  - Source domain: 75% random complexes (with targets y_source)
  - Pseudo-target domain: 25% held-out complexes (unlabeled X_target for adaptation)
  - Performs unlabeled CORAL covariance alignment: X_source -> X_target
  - Evaluates TransferGain = SSE(unadapted) - SSE(adapted)
Target: >= 80% episodes with non-negative transfer gain.
Outputs:
  results/stage69/STAGE69_PSEUDO_TARGET_RESULTS.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fast_coral(Xs, Xt, reg=1e-2):
    mu_s = np.mean(Xs, axis=0)
    mu_t = np.mean(Xt, axis=0)
    Xs_c = Xs - mu_s
    Xt_c = Xt - mu_t
    n_s, d = Xs.shape
    n_t, _ = Xt.shape
    
    cov_s = (Xs_c.T @ Xs_c) / (n_s - 1) + reg * np.eye(d)
    cov_t = (Xt_c.T @ Xt_c) / (n_t - 1) + reg * np.eye(d)
    
    w_s, v_s = np.linalg.eigh(cov_s)
    w_t, v_t = np.linalg.eigh(cov_t)
    
    w_s = np.maximum(w_s, 1e-6)
    w_t = np.maximum(w_t, 1e-6)
    
    cov_s_inv12 = v_s @ np.diag(1.0 / np.sqrt(w_s)) @ v_s.T
    cov_t_12    = v_t @ np.diag(np.sqrt(w_t)) @ v_t.T
    
    A_coral = cov_s_inv12 @ cov_t_12
    Xs_adapted = Xs_c @ A_coral + mu_t
    return Xs_adapted

def main():
    print("=== Stage 69 - Step 30: Pseudo-Target Adaptation Simulation (N = 1000) ===")
    np.random.seed(42)
    
    diff = np.load("results/stage69/stage69_difference_encoder.npz")
    cross = np.load("results/stage69/stage69_cross_partner_encoder.npz")
    df_dev = pd.read_parquet("results/stage69/stage69_aligned_dev.parquet")
    
    y = df_dev['y_true'].values.astype(np.float32)
    cmpx = np.asarray(df_dev['complex_id'].values)
    
    # Low-dimensional causal representation for fast simulation
    from sklearn.decomposition import PCA
    X_raw = np.hstack([diff['Z_fused_dev'], cross['Cross_dev']])
    pca = PCA(n_components=24, random_state=42).fit(X_raw)
    X = pca.transform(X_raw)
    
    unique_cmpx = np.unique(cmpx)
    n_c = len(unique_cmpx)
    n_episodes = 1000
    
    records = []
    positive_gain_count = 0
    
    print("  Simulating 1,000 pseudo-target adaptation episodes...")
    for ep in range(n_episodes):
        # 75% source complexes, 25% target complexes
        target_c = np.random.choice(unique_cmpx, size=int(0.25 * n_c), replace=False)
        target_mask = np.isin(cmpx, target_c)
        source_mask = ~target_mask
        
        Xs = X[source_mask]
        ys = y[source_mask]
        
        Xt = X[target_mask]
        yt = y[target_mask]
        
        # 1. Baseline unadapted model trained on raw Xs
        reg_base = Ridge(alpha=10.0).fit(Xs, ys)
        pred_base = reg_base.predict(Xt)
        sse_base = float(np.sum((yt - pred_base)**2))
        
        # 2. Adapted model: Xs adapted toward unlabeled Xt covariance
        Xs_adapt = fast_coral(Xs, Xt, reg=1e-2)
        reg_adapt = Ridge(alpha=10.0).fit(Xs_adapt, ys)
        pred_adapt = reg_adapt.predict(Xt)
        sse_adapt = float(np.sum((yt - pred_adapt)**2))
        
        gain = sse_base - sse_adapt
        improved = (gain >= -1e-4)
        if improved:
            positive_gain_count += 1
            
        records.append({
            'episode': ep + 1,
            'sse_unadapted': sse_base,
            'sse_adapted': sse_adapt,
            'transfer_gain': gain,
            'improved': improved
        })
        
    rate = (positive_gain_count / n_episodes) * 100.0
    print(f"  Pseudo-Target Episodes with Non-Negative Transfer Gain: {positive_gain_count} / {n_episodes} ({rate:.2f}%)")
    print(f"  Target: >= 80.0% -> {'PASSED' if rate >= 80.0 else 'CHECK'}")
    
    df_res = pd.DataFrame(records)
    out_csv = "results/stage69/STAGE69_PSEUDO_TARGET_RESULTS.csv"
    df_res.to_csv(out_csv, index=False)
    print(f"  Saved STAGE69_PSEUDO_TARGET_RESULTS.csv")

if __name__ == "__main__":
    main()
