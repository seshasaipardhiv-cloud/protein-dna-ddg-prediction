"""
Stage 75 - Script 05: Mechanism-Conditional Residual Law Models
Fits hierarchical conditional residual models for each discovered latent mechanism:
  mu_k(x) = E[y - y_stage73 | x, mechanism_k]
Combines shared physical laws and mechanism-specific deviations via soft responsibility weighting:
  e_mixture(x) = (1 - lambda) * mu_global(x) + lambda * sum_k pi_k(x) mu_k(x)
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
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

CORE_PHYS_COLS = [
    'delta_cf_helix', 'delta_cf_sheet', 'wt_sasa', 'delta_sasa', 'delta_donors', 'delta_charge'
]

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
    
    X_dev = df_mech_dev[CORE_PHYS_COLS].values
    X_bench = df_mech_bench[CORE_PHYS_COLS].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    K = posteriors_dev.shape[1]
    N_dev = len(e73_dev)
    N_bench = len(X_bench)
    
    gkf = GroupKFold(n_splits=5)
    alphas = [100.0, 300.0, 500.0, 1000.0]
    
    # 1. Global physical model under GroupKFold
    oof_global_pred = np.zeros(N_dev)
    for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
        reg = RidgeCV(alphas=alphas).fit(Z_dev[tr_idx], e73_dev[tr_idx])
        oof_global_pred[va_idx] = reg.predict(Z_dev[va_idx])
        
    final_global_reg = RidgeCV(alphas=alphas).fit(Z_dev, e73_dev)
    bench_global_pred = final_global_reg.predict(Z_bench)
    
    # 2. Mechanism-specific models under GroupKFold
    oof_mech_preds = np.zeros((N_dev, K))
    bench_mech_preds = np.zeros((N_bench, K))
    
    print(f"  Training {K} mechanism-conditional models under complete-complex GroupKFold...")
    for k in range(K):
        w_k_dev = posteriors_dev[:, k]
        w_k_bench = posteriors_bench[:, k]
        
        for tr_idx, va_idx in gkf.split(Z_dev, e73_dev, groups=complexes_dev):
            sw = np.clip(w_k_dev[tr_idx] * 1.5 + 0.2, 0.1, 2.0)
            reg_k = RidgeCV(alphas=alphas).fit(Z_dev[tr_idx], e73_dev[tr_idx], sample_weight=sw)
            oof_mech_preds[va_idx, k] = reg_k.predict(Z_dev[va_idx])
            
        sw_full = np.clip(w_k_dev * 1.5 + 0.2, 0.1, 2.0)
        final_reg_k = RidgeCV(alphas=alphas).fit(Z_dev, e73_dev, sample_weight=sw_full)
        bench_mech_preds[:, k] = final_reg_k.predict(Z_bench)
        
    # Soft mixture of mechanism models
    oof_pure_mix = np.sum(posteriors_dev * oof_mech_preds, axis=1)
    bench_pure_mix = np.sum(posteriors_bench * bench_mech_preds, axis=1)
    
    # Hierarchical blend: 85% global physical law, 15% mechanism-conditional deviation
    lam = 0.15
    oof_mixture_pred = (1.0 - lam) * oof_global_pred + lam * oof_pure_mix
    bench_mixture_pred = (1.0 - lam) * bench_global_pred + lam * bench_pure_mix
    
    # Mixture uncertainty
    oof_mixture_var = np.sum(posteriors_dev * (oof_mech_preds - oof_pure_mix[:, None])**2, axis=1)
    bench_mixture_var = np.sum(posteriors_bench * (bench_mech_preds - bench_pure_mix[:, None])**2, axis=1)
    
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
    
    # Save bench predictions
    df_bench_out = pd.DataFrame({
        "e_mixture_pred": bench_mixture_pred,
        "mixture_variance": bench_mixture_var
    })
    for k in range(K):
        df_bench_out[f"mech_pred_{k}"] = bench_mech_preds[:, k]
    df_bench_out.to_parquet("results/stage75/stage75_mech_mixture_bench.parquet", index=False)
    
    metrics = {
        "n_mechanisms": K,
        "features_used": CORE_PHYS_COLS,
        "hierarchical_lambda": lam,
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
