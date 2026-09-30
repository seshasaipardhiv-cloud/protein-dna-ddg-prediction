"""
Stage 74 - Script 09: Hierarchical Complex Latent Shift & Scale Calibration
Learns the complex-level latent shift s_i = g(z_complex, i) using unlabeled context.
Evaluates shrinkage strengths [0.0, 0.10, 0.25, 0.50, 0.75, 1.00] under complete-complex
GroupKFold to select the optimal calibration shrinkage factor alpha*.
Outputs:
  results/stage74/stage74_calibration_metrics.json
  results/stage74/stage74_complex_shift_dev.npy
  results/stage74/stage74_complex_shift_bench.npy
"""
import json
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.preprocessing import StandardScaler

def main():
    print("=== Stage 74 - Step 09: Complex Latent Calibration & Shrinkage ===")
    os.makedirs("results/stage74", exist_ok=True)
    
    # 1. Load Data
    df_dev = pd.read_parquet("results/stage70/stage70_aligned_dev.parquet")
    y_true_dev = df_dev['y_true'].values
    y_s66_dev = df_dev['y_stage66'].values
    e_dev = y_true_dev - y_s66_dev
    complexes_dev = df_dev['complex_id'].values
    
    z_dev = np.load("results/stage74/stage74_complex_latent_dev.npy")
    z_bench = np.load("results/stage74/stage74_complex_latent_bench.npy")
    
    scaler_z = StandardScaler().fit(z_dev)
    Z_lat_dev = scaler_z.transform(z_dev)
    Z_lat_bench = scaler_z.transform(z_bench)
    
    # 2. Test Shrinkage Strengths under 5-Fold GroupKFold
    shrinkage_grid = [0.0, 0.10, 0.25, 0.50, 0.75, 1.00]
    gkf = GroupKFold(n_splits=5)
    
    raw_oof_shift = np.zeros(len(e_dev))
    for tr_idx, va_idx in gkf.split(Z_lat_dev, e_dev, groups=complexes_dev):
        reg = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_lat_dev[tr_idx], e_dev[tr_idx])
        raw_oof_shift[va_idx] = reg.predict(Z_lat_dev[va_idx])
        
    shrinkage_results = {}
    print("\n  Evaluating Complex Latent Shift Shrinkage Grid (GroupKFold):")
    print(f"  {'Shrinkage alpha':<18} | {'CV MSE':>9} | {'dSSE vs S66':>12} | {'Max Shift':>10}")
    print("  " + "-"*55)
    
    base_sse = float(np.sum(e_dev**2))
    best_alpha = 0.0
    best_mse = float(np.mean(e_dev**2))
    
    for alpha in shrinkage_grid:
        shift_alpha = alpha * np.clip(raw_oof_shift, -0.6, 0.6)
        res_alpha = e_dev - shift_alpha
        sse_alpha = float(np.sum(res_alpha**2))
        mse_alpha = float(np.mean(res_alpha**2))
        dsse = sse_alpha - base_sse
        max_s = float(np.max(np.abs(shift_alpha)))
        
        print(f"  alpha = {alpha:<10.2f} | {mse_alpha:9.4f} | {dsse:+12.4f} | {max_s:10.4f}")
        shrinkage_results[str(alpha)] = {
            "alpha": alpha,
            "cv_mse": mse_alpha,
            "delta_sse": dsse,
            "max_shift": max_s
        }
        
        if mse_alpha < best_mse:
            best_mse = mse_alpha
            best_alpha = alpha
            
    print(f"\n  Selected Optimal Shrinkage: alpha* = {best_alpha:.2f} (MSE={best_mse:.4f})")
    
    # 3. Fit Model on Full Development Data
    final_shift_model = HuberRegressor(epsilon=1.35, max_iter=300).fit(Z_lat_dev, e_dev)
    shift_dev_final = best_alpha * np.clip(raw_oof_shift, -0.6, 0.6)
    raw_bench_shift = final_shift_model.predict(Z_lat_bench)
    shift_bench_final = best_alpha * np.clip(raw_bench_shift, -0.6, 0.6)
    
    np.save("results/stage74/stage74_complex_shift_dev.npy", shift_dev_final)
    np.save("results/stage74/stage74_complex_shift_bench.npy", shift_bench_final)
    
    metrics = {
        "tested_grid": shrinkage_grid,
        "grid_evaluations": shrinkage_results,
        "optimal_alpha": best_alpha,
        "cv_best_mse": best_mse,
        "max_dev_shift": float(np.max(np.abs(shift_dev_final))),
        "max_bench_shift": float(np.max(np.abs(shift_bench_final))),
        "mean_bench_shift": float(np.mean(shift_bench_final))
    }
    with open("results/stage74/stage74_calibration_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("  Saved stage74_calibration_metrics.json")

if __name__ == "__main__":
    main()
