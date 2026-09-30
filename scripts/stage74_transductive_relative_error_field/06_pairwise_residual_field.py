"""
Stage 74 - Script 06: Pairwise Relative Residual Field Model
Trains a robust model to predict the pairwise residual difference:
  r_ij = (y_i - y_j) - (y_s66_i - y_s66_j) = e_i - e_j
Evaluated under complete-complex GroupKFold to ensure zero complex leakage.
Outputs:
  results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv
  results/stage74/stage74_pairwise_metrics.json
  results/stage74/stage74_pairwise_oof.parquet
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler

PAIR_FEAT_COLS = [
    "diff_s66", "diff_charge", "diff_volume", "diff_hydropathy",
    "diff_contact_density", "diff_total_contacts", "diff_hb_total",
    "diff_delta_elec", "diff_delta_vdw", "diff_mut_sasa",
    "diff_exp_mean", "diff_exp_std", "feat_dist",
    "same_charge_sign", "same_volume_sign"
]

def main():
    print("=== Stage 74 - Step 06: Pairwise Relative Residual Field Model ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    df_pairs_dev = pd.read_parquet("results/stage74/stage74_pairs_dev.parquet")
    df_pairs_bench = pd.read_parquet("results/stage74/stage74_pairs_bench.parquet")
    
    X_dev = df_pairs_dev[PAIR_FEAT_COLS].values
    r_dev = df_pairs_dev['r_ij'].values
    groups_dev = df_pairs_dev['complex_id'].values
    
    X_bench = df_pairs_bench[PAIR_FEAT_COLS].values
    
    scaler = StandardScaler().fit(X_dev)
    Z_dev = scaler.transform(X_dev)
    Z_bench = scaler.transform(X_bench)
    
    # 1. Complete-Complex GroupKFold Evaluation
    gkf = GroupKFold(n_splits=5)
    r_oof = np.zeros(len(r_dev))
    
    print(f"  Training Pairwise Residual Field under 5-Fold Complete-Complex GroupKFold (N={len(df_pairs_dev)} pairs)...")
    for tr_idx, va_idx in gkf.split(Z_dev, r_dev, groups=groups_dev):
        reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev[tr_idx], r_dev[tr_idx])
        r_oof[va_idx] = reg.predict(Z_dev[va_idx])
        
    mse_oof = float(np.mean((r_dev - r_oof)**2))
    mae_oof = float(np.mean(np.abs(r_dev - r_oof)))
    r_corr = float(np.corrcoef(r_dev, r_oof)[0, 1])
    baseline_mse = float(np.mean(r_dev**2))
    
    print(f"    Baseline Pairwise MSE (r_ij = 0): {baseline_mse:.4f}")
    print(f"    Model Pairwise MSE:                {mse_oof:.4f} (Reduction: {baseline_mse - mse_oof:+.4f})")
    print(f"    Pairwise MAE:                      {mae_oof:.4f}")
    print(f"    Pairwise Pearson r:                {r_corr:.4f}")
    
    df_pairs_dev['r_oof_pred'] = r_oof
    df_pairs_dev.to_parquet("results/stage74/stage74_pairwise_oof.parquet", index=False)
    
    # 2. Fit Final Model on Full Development Data
    final_model = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_dev, r_dev)
    r_pred_bench = final_model.predict(Z_bench)
    
    # 3. Assemble and Save Benchmark STAGE74_PAIRWISE_PREDICTIONS.csv
    df_pred_out = df_pairs_bench[[
        "complex_id", "idx_i", "idx_j", "diff_s66", "diff_charge", "diff_volume", "feat_dist"
    ]].copy()
    df_pred_out["predicted_pairwise_residual"] = r_pred_bench
    df_pred_out["predicted_abs_residual"] = np.abs(r_pred_bench)
    df_pred_out["predicted_sign"] = np.sign(r_pred_bench)
    
    out_csv = "results/stage74/STAGE74_PAIRWISE_PREDICTIONS.csv"
    df_pred_out.to_csv(out_csv, index=False)
    print(f"  Saved STAGE74_PAIRWISE_PREDICTIONS.csv ({len(df_pred_out)} rows)")
    
    metrics = {
        "n_dev_pairs": len(df_pairs_dev),
        "n_dev_complexes": int(df_pairs_dev['complex_id'].nunique()),
        "n_bench_pairs": len(df_pairs_bench),
        "n_bench_complexes": int(df_pairs_bench['complex_id'].nunique()),
        "baseline_pair_mse": baseline_mse,
        "cv_pair_mse": mse_oof,
        "cv_pair_mae": mae_oof,
        "cv_pair_pearson_r": r_corr
    }
    with open("results/stage74/stage74_pairwise_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

if __name__ == "__main__":
    main()
