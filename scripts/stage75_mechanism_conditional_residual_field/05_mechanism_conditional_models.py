"""
Stage 75 - Script 05: Mechanism-Conditional Residual Law Models
Fits conditional residual models for each discovered latent mechanism:
  mu_k(x) = E[y - y_stage73 | x, mechanism_k]
Combines them via soft probability weighting:
  e_mixture(x) = sum_k pi_k(x) mu_k(x)
Evaluated strictly under complete-complex GroupKFold to guarantee zero complex leakage.
Outputs:
  results/stage75/stage75_mech_mixture_dev.parquet
  results/stage75/stage75_mech_mixture_bench.parquet
  results/stage75/stage75_mech_mixture_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 75 - Step 05: Mechanism-Conditional Residual Law Models ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    df_mech_dev = pd.read_parquet("results/stage75/stage75_mech_feat_dev.parquet")
    df_mech_bench = pd.read_parquet("results/stage75/stage75_mech_feat_bench.parquet")
    
    df_oof73 = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_true_dev = df_oof73['y_true'].values
    y_s73_dev = df_oof73['y_stage73'].values
    e73_dev = y_true_dev - y_s73_dev
    complexes_dev = df_mech_dev['complex_id'].values
    
    posteriors_dev = np.load("results/stage75/stage75_mech_posteriors_dev.npy")
    posteriors_bench = np.load("results/stage75/stage75_mech_posteriors_bench.npy")
    
    feature_cols = [c for c in df_mech_dev.columns if c not in ['complex_id', 'mutation_id']]
    X_dev = df_mech_dev[feature_cols].values
    X_bench = df_mech_bench[feature_cols].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    K = posteriors_dev.shape[1]
    N_dev = len(e73_dev)
    N_bench = len(X_bench)
    
    gkf = GroupKFold(n_splits=5)
    
    # 1. Evaluate mechanism-specific models under GroupKFold
    oof_mech_preds = np.zeros((N_dev, K))
    
    print(f"  Training {K} mechanism-conditional models under complete-complex GroupKFold...")
    for k in range(K):
        w_k = posteriors_dev[:, k]
        for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
            # Weight samples by mechanism responsibility
            sw = np.clip(w_k[tr_idx], 0.05, 1.0)
            reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tr_idx], e73_dev[tr_idx], sample_weight=sw)
            oof_mech_preds[va_idx, k] = reg.predict(Z_dev[va_idx])
            
    # Mixture prediction on dev OOF
    oof_mixture_pred = np.sum(posteriors_dev * oof_mech_preds, axis=1)
    
    # Mixture uncertainty on dev
    oof_mixture_var = np.sum(posteriors_dev * (oof_mech_preds - oof_mixture_pred[:, None])**2, axis=1)
    
    base_sse = float(np.sum(e73_dev**2))
    mix_sse = float(np.sum((e73_dev - oof_mixture_pred)**2))
    d_sse = mix_sse - base_sse
    
    print(f"\n  Stage 73 Residual Baseline SSE (e = 0): {base_sse:.4f}")
    print(f"  Mechanism Mixture OOF SSE:             {mix_sse:.4f} (dSSE: {d_sse:+.4f})")
    print(f"  Correlation with Residual:             {float(np.corrcoef(e73_dev, oof_mixture_pred)[0, 1]):.4f}")
    
    # Save dev predictions
    df_dev_out = pd.DataFrame({
        "e73_true": e73_dev,
        "e_mixture_pred": oof_mixture_pred,
        "mixture_variance": oof_mixture_var
    })
    for k in range(K):
        df_dev_out[f"mech_pred_{k}"] = oof_mech_preds[:, k]
    df_dev_out.to_parquet("results/stage75/stage75_mech_mixture_dev.parquet", index=False)
    
    # 2. Fit Final Mechanism Models on Full Development Data
    bench_mech_preds = np.zeros((N_bench, K))
    for k in range(K):
        sw = np.clip(posteriors_dev[:, k], 0.05, 1.0)
        final_reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev, e73_dev, sample_weight=sw)
        bench_mech_preds[:, k] = final_reg.predict(Z_bench)
        
    bench_mixture_pred = np.sum(posteriors_bench * bench_mech_preds, axis=1)
    bench_mixture_var = np.sum(posteriors_bench * (bench_mech_preds - bench_mixture_pred[:, None])**2, axis=1)
    
    df_bench_out = pd.DataFrame({
        "e_mixture_pred": bench_mixture_pred,
        "mixture_variance": bench_mixture_var
    })
    for k in range(K):
        df_bench_out[f"mech_pred_{k}"] = bench_mech_preds[:, k]
    df_bench_out.to_parquet("results/stage75/stage75_mech_mixture_bench.parquet", index=False)
    
    metrics = {
        "n_mechanisms": K,
        "dev_baseline_sse": base_sse,
        "dev_mixture_sse": mix_sse,
        "delta_sse": d_sse,
        "dev_mixture_r": float(np.corrcoef(e73_dev, oof_mixture_pred)[0, 1]),
        "bench_mean_abs_prediction": float(np.mean(np.abs(bench_mixture_pred)))
    }
    with open("results/stage75/stage75_mech_mixture_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_mech_mixture_metrics.json")

if __name__ == "__main__":
    main()
