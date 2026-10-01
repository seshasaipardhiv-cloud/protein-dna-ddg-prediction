"""
Stage 75 - Script 09: Expert Latent Field & Unsupervised Consensus
Extracts unsupervised residual representations from the Stage 70 expert bank:
  Delta_k = expert_k - Stage73
Extracts:
  - Consensus direction & magnitude
  - Disagreement across experts
  - 3-dimensional low-rank SVD manifold
  - Mechanism-specific expert concordance
No direct expert routing; used strictly as a secondary residual-field feature.
Outputs:
  results/stage75/STAGE75_EXPERT_LATENT.csv
  results/stage75/stage75_expert_latent_dev.npy
  results/stage75/stage75_expert_latent_bench.npy
  results/stage75/stage75_expert_metrics.json
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import RidgeCV, HuberRegressor
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 75 - Step 09: Expert Latent Field Signal ===")
    os.makedirs("results/stage75", exist_ok=True)
    
    # 1. Load Data
    df_oof_exp = pd.read_csv("results/stage70/STAGE70_EXPERT_PREDICTIONS_OOF.csv")
    df_bench_exp = pd.read_csv("results/stage70/stage70_expert_predictions_bench.csv")
    
    df_s73_oof = pd.read_csv("results/stage73/STAGE73_OOF_PREDICTIONS.csv")
    y_s73_dev = df_s73_oof['y_stage73'].values
    y_true_dev = df_s73_oof['y_true'].values
    e73_dev = y_true_dev - y_s73_dev
    complexes_dev = df_s73_oof['complex_id'].values
    
    # Strictly load only non-target columns for benchmark
    df_s73_bench = pd.read_csv("results/stage73/STAGE73_PREDICTIONS.csv", usecols=['mutation_id', 'complex_id', 'wild_type', 'mutant', 'y_stage73'])
    y_s73_bench = df_s73_bench['y_stage73'].values
    
    exp_cols = [c for c in df_oof_exp.columns if c.startswith('pred_') and c != 'pred_s66']
    
    # Residuals of each expert relative to Stage 73: Delta_k = expert_k - Stage73
    E_dev = df_oof_exp[exp_cols].values
    E_bench = df_bench_exp[exp_cols].values
    
    Delta_dev = E_dev - y_s73_dev[:, None]
    Delta_bench = E_bench - y_s73_bench[:, None]
    
    # 2. Consensus and Disagreement
    cons_mean_dev = np.mean(Delta_dev, axis=1)
    cons_std_dev = np.std(Delta_dev, axis=1)
    cons_sign_dev = np.sign(cons_mean_dev)
    
    cons_mean_bench = np.mean(Delta_bench, axis=1)
    cons_std_bench = np.std(Delta_bench, axis=1)
    cons_sign_bench = np.sign(cons_mean_bench)
    
    # Agreement rate: fraction of experts agreeing on the sign of the mean delta
    agree_dev = np.mean(np.sign(Delta_dev) == cons_sign_dev[:, None], axis=1)
    agree_bench = np.mean(np.sign(Delta_bench) == cons_sign_bench[:, None], axis=1)
    
    # 3. Low-Rank Manifold via SVD (3 components)
    scaler = StandardScaler().fit(Delta_dev)
    Z_delta_dev = scaler.transform(Delta_dev)
    Z_delta_bench = scaler.transform(Delta_bench)
    
    svd = TruncatedSVD(n_components=3, random_state=42).fit(Z_delta_dev)
    svd_dev = svd.transform(Z_delta_dev)
    svd_bench = svd.transform(Z_delta_bench)
    
    # Evaluate predictive power of expert latent signal under GroupKFold
    gkf = GroupKFold(n_splits=5)
    oof_exp_pred = np.zeros(len(e73_dev))
    for tr_idx, va_idx in gkf.split(svd_dev, e73_dev, groups=complexes_dev):
        reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(svd_dev[tr_idx], e73_dev[tr_idx])
        oof_exp_pred[va_idx] = reg.predict(svd_dev[va_idx])
        
    final_exp_reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(svd_dev, e73_dev)
    bench_exp_pred = final_exp_reg.predict(svd_bench)
    
    print("\n  Expert Latent Field Summary:")
    print(f"    Variance Explained (3 components): {np.sum(svd.explained_variance_ratio_)*100:.1f}%")
    print(f"    Correlation with Residual e73:     {float(np.corrcoef(e73_dev, oof_exp_pred)[0, 1]):.4f}")
    print(f"    Mean Expert Disagreement (Dev):   {np.mean(cons_std_dev):.4f}")
    print(f"    Mean Expert Disagreement (Bench): {np.mean(cons_std_bench):.4f}")
    
    # 4. Save Artifacts
    np.save("results/stage75/stage75_expert_latent_dev.npy", oof_exp_pred)
    np.save("results/stage75/stage75_expert_latent_bench.npy", bench_exp_pred)
    
    df_exp_bench = pd.DataFrame({
        "mutation_id": df_s73_bench['mutation_id'],
        "complex_id": df_s73_bench['complex_id'],
        "wild_type": df_s73_bench['wild_type'],
        "mutant": df_s73_bench['mutant'],
        "expert_mean_delta": cons_mean_bench,
        "expert_disagreement": cons_std_bench,
        "expert_sign_agreement": agree_bench,
        "svd_coord_0": svd_bench[:, 0],
        "svd_coord_1": svd_bench[:, 1],
        "svd_coord_2": svd_bench[:, 2],
        "expert_latent_prediction": bench_exp_pred
    })
    out_csv = "results/stage75/STAGE75_EXPERT_LATENT.csv"
    df_exp_bench.to_csv(out_csv, index=False)
    print(f"  Saved STAGE75_EXPERT_LATENT.csv ({len(df_exp_bench)} rows)")
    
    metrics = {
        "n_experts": len(exp_cols),
        "svd_variance_explained": float(np.sum(svd.explained_variance_ratio_)),
        "dev_expert_correlation": float(np.corrcoef(e73_dev, oof_exp_pred)[0, 1]),
        "mean_disagreement_bench": float(np.mean(cons_std_bench))
    }
    with open("results/stage75/stage75_expert_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage75_expert_metrics.json")

if __name__ == "__main__":
    main()
